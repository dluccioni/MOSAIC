# -----------------------------------------------------------------------------
# Modules
# -----------------------------------------------------------------------------
import numpy as np
import pandas as pd
import json
import os
import sys
import gc
import math
import time
import threading
import traceback
import warnings
import hashlib
import itertools
from Logging import logging
import hardware
try:
    import cupy as cp
    import cupyx
except ImportError:
    cp = None
    cupyx = None
from cffi import FFI

# Compiled helpers are built once per process: CFFI modules by name, the
# free-space propagator kernel per device.
_CFFI_CACHE = {}
_PROP_KERNEL_CACHE = {}


def polarization_from_rate(rho):
    """
    Degree of linear polarization and its unit vector for a beam along +x,
    from the classical perpendicular fraction rho.

    rho = 0.5 is unpolarized.  rho > 0.5 means a fraction 2 rho - 1 is
    polarized along lab y (normal to the x-z scattering plane); rho < 0.5
    means a fraction 1 - 2 rho is polarized along lab z.  The per-event
    factor P = (1 - p)(1 + cos^2 2theta)/2 + p (1 - (e . r)^2) then equals
    rho + (1 - rho) cos^2 2theta for pixels in the x-z plane.

    Returns:
        tuple[float, float, float, float]: (p, ex, ey, ez).
    """
    rho = float(np.clip(rho, 0.0, 1.0))
    p = abs(2.0 * rho - 1.0)
    return (p, 0.0, 1.0, 0.0) if rho >= 0.5 else (p, 0.0, 0.0, 1.0)


def _cffi_compile_args():
    """Compiler flags for the cffi CPU kernels; see hardware.cffi_compile_args."""
    return hardware.cffi_compile_args()
import databases.scattering
import importlib.resources as pkg_resources

# -----------------------------------------------------------------------------
# Class
# -----------------------------------------------------------------------------
def _centred_kernel_fft(kernel, shape, xp=np):
    """FFT of a small odd-sized kernel centred on index 0 of a periodic grid.

    ``fft2(kernel, s=shape)`` puts the kernel's centre at (rad, rad), so a
    convolution with it shifts the map by rad pixels along both axes; here the
    kernel is wrapped around the origin first, so the blur leaves features in
    place. Used by the optional per-slice Gaussian blur (kernel_radius).
    """
    ky, kx = int(kernel.shape[0]), int(kernel.shape[1])
    pad = xp.zeros(tuple(int(n) for n in shape), dtype=kernel.dtype)
    pad[:ky, :kx] = kernel
    pad = xp.roll(pad, (-(ky // 2), -(kx // 2)), axis=(0, 1))
    return xp.fft.fft2(pad)


class beam(logging):
    
    # -------------------------------------------------------------------------
    # Logging configuration
    # -------------------------------------------------------------------------
    __log_top__ = (
        "atomic_scattering_kinematic",
        "atomic_scattering_dynamical",
        "atomic_transmission",
        "atomic_direct_interaction",
        "precompute_depth_ein_all_chunks",
        "wavefield_propagation",
        "create_beam",
        "read_beam_metadata",
        "write_beam_metadata"
    )

    # -----------------------------------------------------------------------------
    # Functions
    # -----------------------------------------------------------------------------
    ## Initialization    
    def __init__(self, directory=os.getcwd()):
        """
        Initialize a beam instance.

        Args:
            directory (str): Where beam metadata is read and written; created if
                missing.

        Also sets the SI constants h, c, q and caches h/q for eV-to-wavelength
        conversion.
        """
        super().__init__(log_name="beam")
        self.directory = directory
        self._direction = None
        self._energy = None
        self._wavelength = None
        self._pol_perp_rate = 0.5  # Default: unpolarized
        self._pol_direction = None  # explicit polarization vector (lab frame), or None
        self._pol_degree = None     # explicit degree of linear polarization, or None
        if not os.path.isdir(self.directory):
            os.makedirs(self.directory)
        # Constants (SI units)
        self._h = 6.62607015e-34
        self._c = 299792458
        self._q = 1.602176634e-19
        self._hq = self._h / self._q

    _DB_CACHE = {}          # parsed scattering tables, shared by all instances
    _MORTON_KERNEL = None   # compiled Morton-code kernel, built on first use

    def _set_polarization(self, pol_perp_rate, pol_direction=None, pol_degree=None):
        """Store the incident polarization (see create_beam)."""
        self._pol_perp_rate = float(np.clip(pol_perp_rate, 0.0, 1.0))
        self._pol_direction = (None if pol_direction is None
                               else np.asarray(pol_direction, dtype=np.float64).reshape(3))
        self._pol_degree = None if pol_degree is None else float(np.clip(pol_degree, 0.0, 1.0))

    def _polarization_state(self):
        """
        Degree of linear polarization p and its unit vector e, normal to the beam.

        The kernels scale each scattered amplitude by sqrt(P) with
        P = (1 - p)(1 + cos^2 2theta)/2 + p (1 - (e . r)^2), r the unit vector
        from the atom to the pixel.  Without an explicit vector, pol_perp_rate
        rho maps to p = |2 rho - 1| along lab y (rho >= 0.5) or lab z
        (rho < 0.5); see create_beam.

        Returns:
            tuple[float, float, float, float]: (p, ex, ey, ez).
        """
        khat = np.asarray(getattr(self, "_direction", (1.0, 0.0, 0.0)), dtype=np.float64)
        khat = khat / np.linalg.norm(khat)
        rho = float(getattr(self, "_pol_perp_rate", 0.5))
        p = getattr(self, "_pol_degree", None)
        e = getattr(self, "_pol_direction", None)
        p_rate, ex, ey, ez = polarization_from_rate(rho)
        if p is None:
            p = p_rate
        if e is None:
            e = np.array([ex, ey, ez])
        e = np.asarray(e, dtype=np.float64)
        e = e - np.dot(e, khat) * khat
        if np.linalg.norm(e) < 1e-12:
            # Requested vector lies along the beam: fall back to a transverse axis.
            for axis in (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
                e = axis - np.dot(axis, khat) * khat
                if np.linalg.norm(e) >= 1e-12:
                    break
        e = e / np.linalg.norm(e)
        return float(p), float(e[0]), float(e[1]), float(e[2])

    def create_beam(self,
                    energy,
                    eV=True,
                    beam_shape="rectangular",
                    beam_size=(1000.0, 1000.0),
                    beam_samples=(256, 256),
                    beam_profile="uniform",
                    gaussian_waist=None,
                    pol_perp_rate=0.5,
                    pol_direction=None,
                    pol_degree=None):
        """
        Configure a forward-propagating (+x) beam and build its transverse grid.

        The direction is fixed to +x because the scattering kernels assume it.

        Polarization enters the scattered amplitude as sqrt(P) per atom-pixel
        pair, with P = (1 - p)(1 + cos^2 2theta)/2 + p (1 - (e . r)^2), where
        p is the degree of linear polarization, e its unit direction and r the
        unit vector from the atom to the pixel.  Give it either explicitly
        (pol_direction, pol_degree) or through pol_perp_rate: rho = 0.5 is
        unpolarized (p = 0); rho > 0.5 means p = 2 rho - 1 polarized along lab
        y, i.e. normal to the x-z scattering plane; rho < 0.5 means
        p = 1 - 2 rho polarized along lab z.  For pixels in the x-z plane this
        equals the classical rho + (1 - rho) cos^2 2theta.

        Args:
            energy (float): Beam energy in eV, or in J when eV is False.
            eV (bool): Energy unit flag.
            beam_shape (str): "rectangular" or "circular" support.
            beam_size (tuple[float, float]): Support size (u, v) in angstrom.
            beam_samples (tuple[int, int]): Grid samples (Ny, Nz).
            beam_profile (str): "uniform" or "gaussian" amplitude profile.
            gaussian_waist (tuple[float, float] or None): 1/e^2 radii (wy, wz) in
                angstrom; None means half of beam_size per axis.
            pol_perp_rate (float): Perpendicular polarization fraction in [0, 1].
            pol_direction (array-like or None): Lab-frame polarization vector;
                its component along the beam is removed and it is normalised.
            pol_degree (float or None): Degree of linear polarization in [0, 1].
        """
        # Kernels assume a +x beam
        self._direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        # Energy (eV) -> wavelength
        if not eV:
            energy = energy / self._q
        self._energy = float(energy)
        self._wavelength = self._hq * self._c / self._energy

        # Only kx is nonzero for +x propagation
        k = 2.0 * np.pi / self._wavelength
        self._kx_scalar = np.float32(k)
        self._ky_scalar = np.float32(0.0)
        self._kz_scalar = np.float32(0.0)

        self._beam_shape   = str(beam_shape).lower()
        self._beam_size    = (float(beam_size[0]), float(beam_size[1]))
        self._beam_samples = (int(beam_samples[0]), int(beam_samples[1]))
        self._beam_profile = str(beam_profile).lower()
        self._gauss_waist  = gaussian_waist

        self._set_polarization(pol_perp_rate, pol_direction, pol_degree)

        # Transverse basis for +x propagation: e1 = +y, e2 = +z
        self._beam_e1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self._beam_e2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        self._init_beam_grid()
        
    def _init_beam_grid(self):
        """
        Build the centered (u, v) transverse grid from beam_size / beam_samples
        and the zero-phase complex field map.

        Sets _beam_Ny/_beam_Nz (grid sizes), _beam_du/_beam_dv (spacings,
        angstrom), _beam_uc/_beam_vc (center indices), _beam_u_centers /
        _beam_v_centers (coordinates, angstrom) and _beam_E0_map (complex64).
        """
        Ny, Nz = self._beam_samples
        Sy, Sz = self._beam_size  # angstrom
        Ny = int(max(1, Ny)); Nz = int(max(1, Nz))
        self._beam_Ny, self._beam_Nz = Ny, Nz

        # angstrom per grid step
        self._beam_du = float(Sy) / Ny
        self._beam_dv = float(Sz) / Nz
        self._beam_uc = (Ny - 1) * 0.5  # center index along u
        self._beam_vc = (Nz - 1) * 0.5  # center index along v

        # Grid coordinates (angstrom)
        u_centers = (np.arange(Ny, dtype=np.float32) - self._beam_uc) * self._beam_du
        v_centers = (np.arange(Nz, dtype=np.float32) - self._beam_vc) * self._beam_dv
        U, V = np.meshgrid(u_centers, v_centers, indexing='ij')  # (Ny, Nz)

        # Support mask
        if self._beam_shape == "circular":
            ry = 0.5 * Sy
            rz = 0.5 * Sz
            mask = ((U / max(ry, 1e-9))**2 + (V / max(rz, 1e-9))**2) <= 1.0
        else:
            mask = np.ones_like(U, dtype=bool)  # full grid

        # Amplitude only; the phase is zero here
        if self._beam_profile == "gaussian":
            wy, wz = self._gauss_waist if (self._gauss_waist is not None) else (0.5 * Sy, 0.5 * Sz)
            wy = max(float(wy), 1e-6); wz = max(float(wz), 1e-6)
            A0 = np.exp(-((U / wy) ** 2 + (V / wz) ** 2)).astype(np.float32)
            A0 *= mask.astype(np.float32)
        else:
            A0 = mask.astype(np.float32)

        self._beam_u_centers = u_centers
        self._beam_v_centers = v_centers
        self._beam_E0_map = (A0.astype(np.float32) + 0.0j).astype(np.complex64)

    def set_wavefield(self, wavefield):
        """
        Replace the built-in entrance field with a user-supplied E0(u, v)
        sampled on the current transverse grid.

        Args:
            wavefield (np.ndarray): Shape (Ny, Nz) = beam_samples, all values
                finite. Real or complex; stored as C-contiguous complex64.

        Sampling: 'ij' indexing, axis 0 is u (+y), axis 1 is v (+z), beam
        along +x. Pitch du = beam_size[0]/Ny, dv = beam_size[1]/Nz (angstrom),
        so sample (i, j) sits at u = (i - (Ny-1)/2)*du, v = (j - (Nz-1)/2)*dv
        and the beam axis passes through fractional index ((Ny-1)/2, (Nz-1)/2).

        Amplitude: no renormalization. Built-in profiles peak at 1; the
        supplied field scales all downstream intensities directly.

        Call this LAST: create_beam() and read_beam_metadata() rebuild the
        field map and overwrite a custom wavefield. Sets _beam_profile to
        'custom-<sha1[:12]>' of the field bytes so on-disk Ein cache keys
        track the field contents.

        Raises:
            ValueError: Wrong shape or non-finite values.
        """
        import hashlib
        arr = np.asarray(wavefield)
        if arr.ndim != 2:
            raise ValueError(
                f"set_wavefield: expected a 2-D array of shape "
                f"({self._beam_Ny}, {self._beam_Nz}), got ndim={arr.ndim}"
            )
        expected_shape = (int(self._beam_Ny), int(self._beam_Nz))
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"set_wavefield: expected shape {expected_shape} "
                f"(beam_samples), got {tuple(arr.shape)}"
            )
        arr = np.ascontiguousarray(arr, dtype=np.complex64)
        if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
            raise ValueError(
                "set_wavefield: wavefield contains non-finite values (NaN/Inf)"
            )
        self._beam_E0_map = arr
        self._beam_profile = "custom-" + hashlib.sha1(arr.tobytes()).hexdigest()[:12]

    def read_beam_metadata(self):
        """
        Restore the beam state from beam_metadata.json: normalized direction,
        k components, transverse basis (e1, e2) and the grid via
        _init_beam_grid(). Accepts older files without beam-grid fields.

        Raises:
            FileNotFoundError: No metadata file in self.directory.
        """
        metadata_filename = os.path.join(self.directory, "beam_metadata.json")
        if not os.path.isfile(metadata_filename):
            raise FileNotFoundError(f"No JSON metadata file found at {metadata_filename}")

        with open(metadata_filename, "r") as f:
            beam_metadata = json.load(f)

        direction = beam_metadata.get("direction", None)
        if direction is None:
            direction = [1.0, 0.0, 0.0]
        self._direction = np.array(direction, dtype=np.float32)
        self._direction = self._direction / np.linalg.norm(self._direction)

        self._energy     = float(beam_metadata.get("energy", self._energy if self._energy is not None else 1.0))
        self._wavelength = float(beam_metadata.get("wavelength",
                                                (self._hq * self._c / self._energy)))

        k = 2.0 * np.pi / self._wavelength
        self._kx_scalar = float(self._direction[0] * k)
        self._ky_scalar = float(self._direction[1] * k)
        self._kz_scalar = float(self._direction[2] * k)

        self._beam_shape = str(beam_metadata.get("beam_shape", "rectangular")).lower()

        # Size (angstrom); defaults if missing or non-positive
        default_size = (1000.0, 1000.0)
        size_list = beam_metadata.get("beam_size", default_size)
        if size_list is None or len(size_list) != 2:
            size_list = default_size
        Sy = float(size_list[0]) if float(size_list[0]) > 0.0 else default_size[0]
        Sz = float(size_list[1]) if float(size_list[1]) > 0.0 else default_size[1]
        self._beam_size = (Sy, Sz)

        # Samples (Ny, Nz)
        samples = beam_metadata.get("beam_samples", None)
        if samples is None or (isinstance(samples, (list, tuple)) and len(samples) != 2):
            samples = (256, 256)
        Ny = int(samples[0]); Nz = int(samples[1])
        Ny = max(1, Ny); Nz = max(1, Nz)
        self._beam_samples = (Ny, Nz)

        # Profile and optional Gaussian waist
        self._beam_profile = str(beam_metadata.get("beam_profile", "uniform")).lower()
        gw = beam_metadata.get("gaussian_waist", None)
        if gw is None:
            # Missing waist: half of the size for a gaussian profile
            if self._beam_profile == "gaussian":
                self._gauss_waist = (0.5 * Sy, 0.5 * Sz)
            else:
                self._gauss_waist = None
        else:
            if isinstance(gw, (list, tuple)) and len(gw) == 2:
                self._gauss_waist = (float(gw[0]), float(gw[1]))
            else:
                # Malformed waist: same default
                self._gauss_waist = (0.5 * Sy, 0.5 * Sz) if self._beam_profile == "gaussian" else None

        # 0.5 = unpolarized; an explicit vector and degree override it
        self._set_polarization(beam_metadata.get("pol_perp_rate", 0.5),
                               beam_metadata.get("pol_direction"),
                               beam_metadata.get("pol_degree"))

        # Transverse basis: the one stored with the beam; otherwise create_beam's
        # (e1 = +y, e2 = +z) for a beam along +x, so that a written and restored
        # beam keeps its grid axes (make_orthonormal_basis gives +z, -y there,
        # which turned the restored grid by 90 deg about x until 9 Dec 2026).
        b1, b2 = beam_metadata.get("basis_e1"), beam_metadata.get("basis_e2")
        dvec = np.asarray(self._direction, dtype=np.float64)
        dvec = dvec / np.linalg.norm(dvec)
        if b1 is not None and b2 is not None:
            e1, e2 = np.asarray(b1, dtype=np.float64), np.asarray(b2, dtype=np.float64)
        elif np.allclose(dvec, [1.0, 0.0, 0.0], atol=1e-6):
            e1, e2 = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        else:
            e1, e2 = self.make_orthonormal_basis(self._direction)
        self._beam_e1 = np.asarray(e1).astype(np.float32)
        self._beam_e2 = np.asarray(e2).astype(np.float32)

        if hasattr(self, "_init_beam_grid"):
            self._init_beam_grid()

    ## Data Handling Functions    
    def write_beam_metadata(self, override_directory=None):
        """
        Write the beam state, including the beam-grid definition, to
        beam_metadata.json.

        Grid fields: beam_samples [Ny, Nz], beam_profile, gaussian_waist
        [wy, wz] in angstrom (1/e^2 radii) or null, and metadata_version
        (>= 2 when the grid is present).

        Args:
            override_directory (str or None): Write here instead of
                self.directory.
        """
        # Tolerate missing attributes
        direction = self._direction.tolist() if getattr(self, "_direction", None) is not None else None
        energy    = getattr(self, "_energy", None)
        wavelength= getattr(self, "_wavelength", None)

        beam_shape   = getattr(self, "_beam_shape", "rectangular")
        beam_size    = list(getattr(self, "_beam_size", (1000.0, 1000.0)))     # angstrom
        beam_samples = getattr(self, "_beam_samples", None)
        if beam_samples is not None:
            beam_samples = [int(beam_samples[0]), int(beam_samples[1])]
        beam_profile = getattr(self, "_beam_profile", "uniform")
        gauss_waist  = getattr(self, "_gauss_waist", None)
        if gauss_waist is not None:
            gauss_waist = [float(gauss_waist[0]), float(gauss_waist[1])]
        pol_perp_rate = getattr(self, "_pol_perp_rate", 0.5)

        beam_metadata = {
            "metadata_version": 2,
            "direction"       : direction,
            "energy"          : energy,
            "wavelength"      : wavelength,
            "beam_shape"      : beam_shape,
            "beam_size"       : beam_size,       # [size_u_angstrom, size_v_angstrom]
            "beam_samples"    : beam_samples,    # [Ny, Nz]
            "beam_profile"    : beam_profile,    # "uniform" | "gaussian"
            "gaussian_waist"  : gauss_waist,     # [wy_angstrom, wz_angstrom] or null
            "pol_perp_rate"   : float(pol_perp_rate),  # Polarization rate [0.0-1.0]
            "pol_direction"   : (None if getattr(self, "_pol_direction", None) is None
                                 else [float(v) for v in self._pol_direction]),
            "pol_degree"      : (None if getattr(self, "_pol_degree", None) is None
                                 else float(self._pol_degree)),
        }
        # The grid's transverse basis, so that read_beam_metadata restores the
        # beam with the axes it was created with.
        if getattr(self, "_beam_e1", None) is not None and getattr(self, "_beam_e2", None) is not None:
            beam_metadata["basis_e1"] = [float(v) for v in self._beam_e1]
            beam_metadata["basis_e2"] = [float(v) for v in self._beam_e2]

        if override_directory is not None:
            metadata_filename = os.path.join(override_directory, "beam_metadata.json")
        else:
            metadata_filename = os.path.join(self.directory, "beam_metadata.json")

        with open(metadata_filename, "w") as f:
            json.dump(beam_metadata, f, indent=4)

    ## Static Functions
    # -------------------------------------
    # General
    @staticmethod
    def make_orthonormal_basis(direction):
        """
        Two unit vectors e1, e2 orthogonal to each other and to direction.

        Args:
            direction (np.ndarray): Shape (3,); need not be normalized.

        Returns:
            tuple[np.ndarray, np.ndarray]: e1, e2 of shape (3,), float32.
        """
        d = direction / np.linalg.norm(direction)

        # Pick an axis that is not almost parallel to d
        if abs(d[0]) < 0.9:
            temp = np.array([1, 0, 0], dtype=np.float32)
        else:
            temp = np.array([0, 1, 0], dtype=np.float32)

        e1 = np.cross(d, temp)
        e1 /= np.linalg.norm(e1)

        e2 = np.cross(d, e1)
        e2 /= np.linalg.norm(e2)

        return e1.astype(np.float32), e2.astype(np.float32)
    
    @staticmethod
    def allocate_pinned_array(np_array, dtype=np.float32):
        """
        Copy a NumPy array into page-locked (pinned) host memory for faster
        host-to-device transfers; the result can be passed to cp.array(...).

        Args:
            np_array (np.ndarray): Source array.
            dtype: dtype of the pinned copy; None keeps np_array.dtype.

        Returns:
            np.ndarray: Same shape as np_array, backed by pinned memory.

        Requires CuPy; does not check that cp is available.
        """
        if dtype is None:
            dtype = np_array.dtype
        shape = np_array.shape
        n_elems = np.prod(shape)

        memptr = cp.cuda.alloc_pinned_memory(
            n_elems * np.dtype(dtype).itemsize
        )
        pinned_arr = np.ndarray(shape=shape, dtype=dtype, buffer=memptr)
        pinned_arr[...] = np_array
        return pinned_arr
    
    @staticmethod
    def parse_f0_db_all(database_name='f0_WaasKirf.dat'):
        """
        Parse Waasmaier-Kirfel f0 parameters for all elements.

        Element sections start with "#S"; parameter lines carry 11 floats
        [a1, a2, a3, a4, a5, c, b1, b2, b3, b4, b5].

        Args:
            database_name (str): Resource file under databases.scattering.

        Returns:
            dict[str, np.ndarray]: Element symbol -> float32 array of shape (11,).
        """
        db_dict = {}
        with pkg_resources.open_text(databases.scattering, database_name) as db_file:
            element = None
            for line in db_file:
                if line.startswith('#S'):
                    element = line.split()[2].strip()
                elif (not line.startswith('#')) and element is not None:
                    params = np.fromiter((float(x) for x in line.split()), dtype=np.float32)
                    if params.size == 11:
                        db_dict[element] = params
        return db_dict

    @staticmethod
    def parse_f1f2_db_all(database_name='f1f2_CromerLiberman.dat'):
        """
        Parse Cromer-Liberman anomalous scattering tables (f1, f2) for all
        elements. Element sections start with "#S"; data rows are
        [Energy_eV, f1, f2].

        Args:
            database_name (str): Resource file under databases.scattering.

        Returns:
            dict[str, np.ndarray]: Element symbol -> float32 array of shape
            (N, 3) with columns [Energy_eV, f1, f2].
        """
        # Parsed once per process and cached; callers must not mutate the
        # returned dict.
        cache_key = ("f1f2", str(database_name))
        cached = beam._DB_CACHE.get(cache_key)
        if cached is not None:
            return cached
        f1f2_dict = {}
        with pkg_resources.open_text(databases.scattering, database_name) as db_file:
            element = None
            param_list = []
            for line in db_file:
                if line.startswith('#S'):
                    if element is not None and len(param_list) > 0:
                        f1f2_dict[element] = np.array(param_list, dtype=np.float32)
                    element = line.split()[2].strip()
                    param_list = []
                elif not line.startswith('#') and element is not None:
                    row_vals = [float(val) for val in line.split()]
                    if len(row_vals) == 3:
                        param_list.append(row_vals)
            # Flush the last element
            if element is not None and len(param_list) > 0:
                f1f2_dict[element] = np.array(param_list, dtype=np.float32)
        beam._DB_CACHE[cache_key] = f1f2_dict
        return f1f2_dict

    @staticmethod
    def get_f1f2_from_params(energy, f1f2_table):
        """
        Piecewise-linear interpolation of f1 + 1j*f2 at the given energy;
        outside the table the end segment is extended linearly.

        Args:
            energy (float): Energy in eV.
            f1f2_table (np.ndarray): Shape (N, 3), columns [Energy_eV, f1, f2],
                ascending in energy.

        Returns:
            complex: f1 + 1j*f2.
        """
        E = energy
        energies = f1f2_table[:, 0]
        idx = np.searchsorted(energies, E)
        if idx >= len(energies):
            idx = len(energies) - 1
        if idx == 0:
            idx = 1

        E0, f10, f20 = energies[idx - 1], f1f2_table[idx - 1, 1], f1f2_table[idx - 1, 2]
        E1, f11, f21 = energies[idx], f1f2_table[idx, 1], f1f2_table[idx, 2]
        denom = (E1 - E0) if (E1 > E0) else 1e-20

        w = (E - E0) / denom
        f1 = f10 + (f11 - f10) * w
        f2 = f20 + (f21 - f20) * w
        return f1 + 1j * f2

    @staticmethod
    def anomalous_term(energy, f1f2_table):
        """
        Anomalous term f' - i f'' of the scattering amplitude.

        Absorbing sign for the exp(+ik|r|) phase (time factor exp(-i w t))
        of every kernel; with exp(+2 pi i h.r) structure factors the same
        atom is f' + i f''.  Both conventions give the same |F(h)|^2.

        Args:
            energy (float): Energy in eV.
            f1f2_table (np.ndarray): Shape (N, 3), columns [Energy_eV, f1, f2].

        Returns:
            complex: f1 - 1j*f2.
        """
        return np.conj(beam.get_f1f2_from_params(energy, f1f2_table))

    @staticmethod
    def _build_f0_zero_dict(db_dict_f0_all):
        """
        f0(0) = c + sum(a1..a5) for each element.

        Args:
            db_dict_f0_all (dict): Element -> [a1..a5, c, b1..b5] parameters.

        Returns:
            dict: Element -> f0(0).
        """
        f0_0_dict = {}
        for el, params in db_dict_f0_all.items():
            a1, a2, a3, a4, a5, c = params[0], params[1], params[2], params[3], params[4], params[5]
            val = float(c + a1 + a2 + a3 + a4 + a5)
            f0_0_dict[el] = val
        return f0_0_dict
    # -------------------------------------
    
    # -------------------------------------
    # Direct Scattering
    @staticmethod
    def compile_compute_scattering_cffi():
        """
        Compile and return the CPU direct-scattering routine (CFFI).

        All geometry and phases are evaluated in double: the path length
        atom -> pixel is ~0.1 m and a wavelength is ~1e-10 m, so single
        precision cannot hold the phase (75 A per ulp of the distance).
        Signature:
            int compute_scattering_cffi(
                int atom_count,
                const double* positions,    // (atom_count, 3) in metres
                const float* f0_params,     // (atom_count, 11)
                const float* f0_zero,       // (atom_count,)
                int remove_forward,         // 0 off, 1 per-pixel cone, 2 smooth window
                const double* win,          // window: {h_y, h_z, sigma_y, sigma_z, Q_W^2} (m, 1/m^2)
                const float* s_anom_real,   // (atom_count,)
                const float* s_anom_imag,   // (atom_count,)
                const float* initial_amp_r, // (atom_count,)
                const float* initial_amp_i, // (atom_count,)
                int Ny, int Nz,
                const double* coords_x,     // (Ny*Nz) in metres
                const double* coords_y,
                const double* coords_z,
                double k_val,               // 2*pi/lambda in rad/m
                int apply_pol,              // 0 or 1
                double pol_deg,             // degree of linear polarization
                double pol_ex, double pol_ey, double pol_ez,  // its unit vector
                int apply_spherical_decay,  // 0 or 1
                float* out_r, float* out_i  // (Ny*Nz), accumulated into
            );
        Returns 0, or 1 if a work buffer could not be allocated.

        Polarization: the amplitude is scaled by sqrt(P) with
        P = (1 - p)(1 + cos^2 2theta)/2 + p (1 - (e . r)^2), r the unit vector
        from the atom to the pixel and cos 2theta = dx / r for a +x beam.

        Returns:
            tuple: (ffi_obj, C_mod) from cffi.verify; needs a working C compiler.
        """
        from cffi import FFI
        if "scatter" in _CFFI_CACHE:
            return _CFFI_CACHE["scatter"]

        c_source = r"""
        #include <math.h>
        #include <stddef.h>
        #include <stdlib.h>

        /* Waasmaier-Kirfel f0 at momentum transfer Q [1/m]. */
        static double get_f0_value(double Q_val, const float* params)
        {
            const double s  = (0.25e-10 / 3.14159265358979323846) * Q_val;  /* sin(th)/lambda [1/A] */
            const double ss = s * s;
            double f0_val = params[5];
            int i;
            for (i = 0; i < 5; i++) {
                f0_val += (double)params[i] * exp(-(double)params[6 + i] * ss);
            }
            return f0_val;
        }

        static double mosaic_sinc3(double x)
        {
            double s;
            if (fabs(x) < 1e-4) { s = 1.0 - x * x / 6.0; }
            else                { s = sin(x) / x; }
            return s * s * s;
        }

        int compute_scattering_cffi(
            int atom_count,
            const double *positions,
            const float *f0_params,
            const float *f0_zero,
            int remove_forward,
            const double *win,
            const float *s_anom_real,
            const float *s_anom_imag,
            const float *initial_amp_r,
            const float *initial_amp_i,
            int Ny, int Nz,
            const double *coords_x,
            const double *coords_y,
            const double *coords_z,
            double k_val,
            int   apply_pol,
            double pol_deg, double pol_ex, double pol_ey, double pol_ez,
            int   apply_spherical_decay,
            float *out_r, float *out_i
        )
        {
            const double TWO_PI = 6.283185307179586;
            const double rE = 2.81794092e-15;  /* classical electron radius [m] */
            const int pixel_count = Ny * Nz;
            int a, p;

            double *Q_cut  = (double*)malloc((size_t)pixel_count * sizeof(double));
            double *R0_arr = (double*)malloc((size_t)pixel_count * sizeof(double));
            double *acc_r  = (double*)calloc((size_t)pixel_count, sizeof(double));
            double *acc_i  = (double*)calloc((size_t)pixel_count, sizeof(double));
            if (!Q_cut || !R0_arr || !acc_r || !acc_i) {
                free(Q_cut); free(R0_arr); free(acc_r); free(acc_i);
                return 1;
            }

            /* Per pixel: distance from the origin, and the forward-removal
               cut-off Q_cut = half the pixel's diagonal in Q space. */
            for (p = 0; p < pixel_count; ++p) {
                const int ix = p % Ny;
                const int iy = p / Ny;
                const double tx = coords_x[p], ty = coords_y[p], tz = coords_z[p];
                const double R0 = sqrt(tx*tx + ty*ty + tz*tz);
                double ux = 0.0, uy = 0.0, uz = 0.0;
                int n_right, n_up;
                double rx, ry, rz, Rr, cos_dx, Qx, cos_dy, Qy;
                R0_arr[p] = R0;
                if (R0 > 0.0) { ux = tx / R0; uy = ty / R0; uz = tz / R0; }

                n_right = (ix + 1 < Ny) ? (p + 1) : ((ix > 0) ? (p - 1) : p);
                rx = coords_x[n_right]; ry = coords_y[n_right]; rz = coords_z[n_right];
                Rr = sqrt(rx*rx + ry*ry + rz*rz);
                cos_dx = (Rr > 0.0) ? (ux*rx + uy*ry + uz*rz) / Rr : 1.0;
                if (cos_dx > 1.0) cos_dx = 1.0;
                if (cos_dx < -1.0) cos_dx = -1.0;
                Qx = k_val * sqrt(fmax(0.0, 2.0 * (1.0 - cos_dx)));

                n_up = (iy + 1 < Nz) ? (p + Ny) : ((iy > 0) ? (p - Ny) : p);
                rx = coords_x[n_up]; ry = coords_y[n_up]; rz = coords_z[n_up];
                Rr = sqrt(rx*rx + ry*ry + rz*rz);
                cos_dy = (Rr > 0.0) ? (ux*rx + uy*ry + uz*rz) / Rr : 1.0;
                if (cos_dy > 1.0) cos_dy = 1.0;
                if (cos_dy < -1.0) cos_dy = -1.0;
                Qy = k_val * sqrt(fmax(0.0, 2.0 * (1.0 - cos_dy)));

                Q_cut[p] = 0.5 * sqrt(Qx*Qx + Qy*Qy);
            }

            for (a = 0; a < atom_count; ++a)
            {
                const double ax = positions[3*a + 0];
                const double ay = positions[3*a + 1];
                const double az = positions[3*a + 2];
                const float *f0p = &f0_params[a*11];
                const double f00  = f0_zero[a];
                const double sanr = s_anom_real[a];
                const double sani = s_anom_imag[a];
                const double amp_r = initial_amp_r[a];
                const double amp_i = initial_amp_i[a];

                for (p = 0; p < pixel_count; ++p)
                {
                    const double dx = coords_x[p] - ax;
                    const double dy = coords_y[p] - ay;
                    const double dz = coords_z[p] - az;
                    const double r = sqrt(dx*dx + dy*dy + dz*dz);
                    double dotv, Q_val, f0_val, s_re, s_im, t_re, t_im;
                    double phase, cph, sph, val_r, val_i, scale;
                    if (r == 0.0) continue;

                    /* +x beam: cos(2 theta) = dx / r, Q = 2 k sin(theta) */
                    dotv  = dx / r;
                    Q_val = k_val * sqrt(fmax(0.0, 2.0 * (1.0 - dotv)));
                    f0_val = get_f0_value(Q_val, f0p);

                    s_re = f0_val + sanr;
                    s_im = sani;
                    if (remove_forward == 2) {
                        /* Smooth window: remove f(0) W~(Q_perp), with Q_perp = k (dy, dz) / r
                           for the +x beam and W the transmission grid's deposition kernel
                           (TSC x Gaussian); win = {h_y, h_z, sigma_y, sigma_z, Q_W^2}. */
                        const double qy = k_val * dy / r, qz = k_val * dz / r;
                        if (qy*qy + qz*qz < win[4]) {
                            const double w = mosaic_sinc3(0.5 * qy * win[0]) * mosaic_sinc3(0.5 * qz * win[1])
                                           * exp(-0.5 * (win[2]*win[2]*qy*qy + win[3]*win[3]*qz*qz));
                            s_re -= w * (f00 + sanr);
                            s_im -= w * sani;
                        }
                    } else if (remove_forward && Q_val < Q_cut[p]) {
                        s_re -= (f00 + sanr);
                        s_im -= sani;
                    }

                    t_re = amp_r * s_re - amp_i * s_im;
                    t_im = amp_r * s_im + amp_i * s_re;

                    /* Incident phase k x at the atom plus the path to the pixel. */
                    phase = fmod(k_val * (ax + r), TWO_PI);
                    cph = cos(phase);
                    sph = sin(phase);
                    val_r = t_re * cph - t_im * sph;
                    val_i = t_re * sph + t_im * cph;

                    scale = rE;
                    if (apply_spherical_decay && R0_arr[p] > 0.0) {
                        scale *= R0_arr[p] / r;
                    }
                    if (apply_pol) {
                        const double er = (pol_ex*dx + pol_ey*dy + pol_ez*dz) / r;
                        double Pf = 0.5 * (1.0 - pol_deg) * (1.0 + dotv*dotv)
                                  + pol_deg * (1.0 - er*er);
                        if (Pf < 0.0) Pf = 0.0;
                        if (Pf > 1.0) Pf = 1.0;
                        scale *= sqrt(Pf);
                    }

                    acc_r[p] += val_r * scale;
                    acc_i[p] += val_i * scale;
                }
            }

            for (p = 0; p < pixel_count; ++p) {
                out_r[p] += (float)acc_r[p];
                out_i[p] += (float)acc_i[p];
            }
            free(Q_cut); free(R0_arr); free(acc_r); free(acc_i);
            return 0;
        }
        """

        ffi_obj = FFI()
        ffi_obj.cdef(r"""
            int compute_scattering_cffi(
                int atom_count,
                const double *positions,
                const float *f0_params,
                const float *f0_zero,
                int remove_forward,
                const double *win,
                const float *s_anom_real,
                const float *s_anom_imag,
                const float *initial_amp_r,
                const float *initial_amp_i,
                int Ny, int Nz,
                const double *coords_x,
                const double *coords_y,
                const double *coords_z,
                double k_val,
                int   apply_pol,
                double pol_deg, double pol_ex, double pol_ey, double pol_ez,
                int   apply_spherical_decay,
                float *out_r, float *out_i
            );
        """)
        C_mod = hardware.cffi_verify(ffi_obj, c_source, "compute_scattering_cffi",
                                     extra_compile_args=_cffi_compile_args())
        _CFFI_CACHE["scatter"] = (ffi_obj, C_mod)
        return ffi_obj, C_mod
    
    @staticmethod
    def _cpu_scatter_numpy(pos_m, f0p, f0z, sanr, sani, amp_r, amp_i, cx, cy, cz, k_val,
                           remove_forward, Ny, Nz, apply_pol, pol_deg, pol_e, apply_decay,
                           out_r, out_i, tile_bytes=256 * 1024 ** 2, window=None):
        """The CPU scattering kernel in NumPy, for machines without a C compiler.

        Same arithmetic as compute_scattering_cffi (double precision, one
        cast to float32 at the end), vectorised over atom tiles sized to
        ``tile_bytes`` of temporaries.  Slower than the C kernel, needs
        nothing beyond NumPy.

        Args:
            pos_m (np.ndarray): (N, 3) float64 positions in metres.
            f0p (np.ndarray): (N, 11) Waasmaier-Kirfel parameters.
            f0z, sanr, sani, amp_r, amp_i (np.ndarray): per-atom f0(0),
                anomalous real/imag, incident amplitude real/imag.
            cx, cy, cz (np.ndarray): pixel coordinates in metres, length Ny*Nz.
            out_r, out_i (np.ndarray): float32 accumulators, added into.

        Returns:
            tuple: (out_r, out_i).
        """
        P = int(Ny) * int(Nz)
        cx = np.asarray(cx, dtype=np.float64)
        cy = np.asarray(cy, dtype=np.float64)
        cz = np.asarray(cz, dtype=np.float64)
        R0 = np.sqrt(cx * cx + cy * cy + cz * cz)
        R0_safe = np.where(R0 > 0, R0, 1.0)
        u = np.stack([cx, cy, cz], axis=1) / R0_safe[:, None]
        u[R0 <= 0] = 0.0
        # Forward-removal cut-off: half the pixel diagonal in Q, from the
        # right and upper neighbours (edge pixels use the inner neighbour).
        p = np.arange(P)
        ix = p % int(Ny)
        iy = p // int(Ny)
        n_right = np.where(ix + 1 < Ny, p + 1, np.where(ix > 0, p - 1, p))
        n_up = np.where(iy + 1 < Nz, p + Ny, np.where(iy > 0, p - Ny, p))

        def _q_step(nb):
            rr = np.stack([cx[nb], cy[nb], cz[nb]], axis=1)
            Rr = np.sqrt((rr * rr).sum(axis=1))
            cosd = np.where(Rr > 0, (u * rr).sum(axis=1) / np.where(Rr > 0, Rr, 1.0), 1.0)
            cosd = np.clip(cosd, -1.0, 1.0)
            return k_val * np.sqrt(np.maximum(0.0, 2.0 * (1.0 - cosd)))
        Qx = _q_step(n_right)
        Qy = _q_step(n_up)
        Q_cut = 0.5 * np.sqrt(Qx * Qx + Qy * Qy)

        pos = np.asarray(pos_m, dtype=np.float64)
        f0p = np.asarray(f0p, dtype=np.float64)
        a_, c_, b_ = f0p[:, 0:5], f0p[:, 5], f0p[:, 6:11]
        f0z = np.asarray(f0z, dtype=np.float64)
        sanr = np.asarray(sanr, dtype=np.float64)
        sani = np.asarray(sani, dtype=np.float64)
        amp_r = np.asarray(amp_r, dtype=np.float64)
        amp_i = np.asarray(amp_i, dtype=np.float64)
        ex, ey, ez = (float(v) for v in pol_e)
        s_fac = 0.25e-10 / np.pi
        rE = 2.81794092e-15
        acc_r = np.zeros(P)
        acc_i = np.zeros(P)
        n_atoms = int(pos.shape[0])
        tile = max(1, int(tile_bytes // max(1, P * 8 * 14)))
        for a0 in range(0, n_atoms, tile):
            a1 = min(a0 + tile, n_atoms)
            ax = pos[a0:a1, 0][:, None]
            ay = pos[a0:a1, 1][:, None]
            az = pos[a0:a1, 2][:, None]
            dx = cx[None, :] - ax
            dy = cy[None, :] - ay
            dz = cz[None, :] - az
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            ok = r > 0
            r_safe = np.where(ok, r, 1.0)
            dotv = dx / r_safe
            Q = k_val * np.sqrt(np.maximum(0.0, 2.0 * (1.0 - dotv)))
            ss = (s_fac * Q) ** 2
            f0 = c_[a0:a1, None] + a_[a0:a1, 0][:, None] * np.exp(-b_[a0:a1, 0][:, None] * ss)
            for i in range(1, 5):
                f0 = f0 + a_[a0:a1, i][:, None] * np.exp(-b_[a0:a1, i][:, None] * ss)
            s_re = f0 + sanr[a0:a1, None]
            s_im = np.broadcast_to(sani[a0:a1, None], s_re.shape)
            if int(remove_forward) == 2:
                # smooth window f(0) W~(Q_perp), Q_perp = k (dy, dz) / r (see the C kernel)
                hy, hz, sy, sz, qw2 = (float(v) for v in window)
                qy = k_val * dy / r_safe
                qz = k_val * dz / r_safe
                inw = (qy * qy + qz * qz) < qw2

                def _sinc3(x):
                    xs = np.where(np.abs(x) < 1e-4, 1.0, x)
                    v = np.where(np.abs(x) < 1e-4, 1.0 - x * x / 6.0, np.sin(xs) / xs)
                    return v * v * v
                w = np.where(inw, _sinc3(0.5 * qy * hy) * _sinc3(0.5 * qz * hz)
                             * np.exp(-0.5 * (sy * sy * qy * qy + sz * sz * qz * qz)), 0.0)
                s_re = s_re - w * (f0z[a0:a1, None] + sanr[a0:a1, None])
                s_im = s_im - w * sani[a0:a1, None]
            elif remove_forward:
                cut = Q < Q_cut[None, :]
                s_re = np.where(cut, s_re - (f0z[a0:a1, None] + sanr[a0:a1, None]), s_re)
                s_im = np.where(cut, s_im - sani[a0:a1, None], s_im)
            ar = amp_r[a0:a1, None]
            ai = amp_i[a0:a1, None]
            t_re = ar * s_re - ai * s_im
            t_im = ar * s_im + ai * s_re
            phase = np.fmod(k_val * (ax + r), 2.0 * np.pi)
            cph = np.cos(phase)
            sph = np.sin(phase)
            val_r = t_re * cph - t_im * sph
            val_i = t_re * sph + t_im * cph
            scale = np.full(r.shape, rE)
            if apply_decay:
                scale = scale * np.where(R0[None, :] > 0, R0_safe[None, :] / r_safe, 1.0)
            if apply_pol:
                er = (ex * dx + ey * dy + ez * dz) / r_safe
                Pf = np.clip(0.5 * (1.0 - pol_deg) * (1.0 + dotv * dotv) + pol_deg * (1.0 - er * er), 0.0, 1.0)
                scale = scale * np.sqrt(Pf)
            acc_r += np.where(ok, val_r * scale, 0.0).sum(axis=0)
            acc_i += np.where(ok, val_i * scale, 0.0).sum(axis=0)
        out_r += acc_r.astype(np.float32)
        out_i += acc_i.astype(np.float32)
        return out_r, out_i

    @staticmethod
    def _ein_bilinear_cpu(
        pos_np,   # (N,3) float32, Angstrom, on host
        tau,      # (NyB,NzB) float32
        phi,      # (NyB,NzB) float32
        E0,       # (NyB,NzB) complex64
        e1, e2, khat,  # (3,) float32
        du, dv, uc, vc,
        s_min, s_max
    ):
        """
        Per-atom entrance field Ein by bilinear sampling of the beam grid.

        Each atom is projected onto beam coordinates (u, v); tau, phi and E0
        are sampled bilinearly there and
            Ein = E0 * exp(-f * tau) * exp(i * f * phi)
        with f in [0, 1] the depth fraction along khat between s_min and s_max.
        Atoms outside the grid get Ein = 0 (no edge replication).

        Args:
            pos_np: (N, 3) float32 atom positions in Angstrom.
            tau, phi: (NyB, NzB) float32 attenuation and phase maps.
            E0: (NyB, NzB) complex64 incident field.
            e1, e2, khat: (3,) float32 transverse basis and beam direction.
            du, dv, uc, vc: grid spacings (Angstrom) and center indices.
            s_min, s_max: depth range along khat in Angstrom.

        Returns:
            np.ndarray: (N,) complex64.
        """
        N = int(pos_np.shape[0])
        out = np.zeros((N,), dtype=np.complex64)
        if N == 0:
            return out

        NyB, NzB = int(tau.shape[0]), int(tau.shape[1])

        # Fractional grid indices in the beam basis
        au =pos_np[:, 0]*e1[0] + pos_np[:, 1]*e1[1] + pos_np[:, 2]*e1[2]
        av = pos_np[:, 0]*e2[0] + pos_np[:, 1]*e2[1] + pos_np[:, 2]*e2[2]
        iu = au / float(du) + float(uc)
        iv = av / float(dv) + float(vc)

        # Atoms outside the grid get zero
        inb =(iu >= 0.0) & (iu <= (NyB - 1)) & (iv >= 0.0) & (iv <= (NzB - 1))
        if not np.any(inb):
            return out

        # Bilinear weights and gather indices
        iu_in = iu[inb]; iv_in = iv[inb]
        i0 = np.floor(iu_in).astype(np.int64)
        j0 = np.floor(iv_in).astype(np.int64)
        i1 = np.clip(i0 + 1, 0, NyB - 1)
        j1 = np.clip(j0 + 1, 0, NzB - 1)

        fu = (iu_in - i0).astype(np.float32)
        fv = (iv_in - j0).astype(np.float32)
        w00 = (1.0 - fu)*(1.0 - fv)
        w01 = (1.0 - fu)*fv
        w10 = fu*(1.0 - fv)
        w11 = fu*fv

        r00 = i0 * NzB + j0
        r01 = i0 * NzB + j1
        r10 = i1 * NzB + j0
        r11 = i1 * NzB + j1

        tau_f = tau.ravel()
        phi_f = phi.ravel()
        E0_f  = E0.ravel()

        tau_s = tau_f[r00]*w00 + tau_f[r01]*w01 + tau_f[r10]*w10 + tau_f[r11]*w11
        phi_s = phi_f[r00]*w00 + phi_f[r01]*w01 + phi_f[r10]*w10 + phi_f[r11]*w11
        E0_s  = E0_f[r00]*w00 + E0_f[r01]*w01 + E0_f[r10]*w10 + E0_f[r11]*w11

        # Depth fraction f in [0, 1] along khat
        s_vals = pos_np[inb, 0]*khat[0] + pos_np[inb, 1]*khat[1] + pos_np[inb, 2]*khat[2]
        denom = float(s_max) - float(s_min)
        if not (denom > 0.0):
            denom = 1.0  # zero-thickness depth window
        f = np.clip((s_vals - float(s_min))/denom, 0.0, 1.0).astype(np.float32)

        amp = np.exp(-f * tau_s).astype(np.float32)
        phase = f * phi_s
        cph = np.cos(phase)
        sph = np.sin(phase)

        real = (E0_s.real * cph - E0_s.imag * sph) * amp
        imag = (E0_s.real * sph + E0_s.imag * cph) * amp
        out[inb] = (real + 1j*imag).astype(np.complex64)
        return out
    
    def set_forward_window(self, mode="window", sigma_px=1.1, tol=1e-4):
        """
        How the kinematic sum removes the forward scattering that the
        transmission engine already carries (remove_forward=True).

        Args:
            mode (str): "window" removes f(0) W~(Q_perp) for every atom-pixel
                pair, with W the transmission grid's deposition kernel (TSC
                times a Gaussian of sigma_px grid cells) and Q_perp the pair's
                scattering vector across the beam; the transmission engine then
                applies the same Gaussian to its maps, so the two terms share
                each scattering vector without gap or overlap. "cone" keeps the
                per-pixel cut of earlier versions (f(0) removed where Q < Q_cut).
                A beam on which this is never called uses "window" with the
                defaults below.
            sigma_px (float): Gaussian width in grid cells, a positive number;
                1.1 puts the window below 1e-3 at the grid's Nyquist frequency.
            tol (float): W~ is evaluated only where its Gaussian envelope
                exceeds tol; 0 < tol < 1.

        The window belongs to the kinematic engine (atomic_scattering_kinematic
        and atomic_direct_interaction). The dynamical engine always removes
        the forward scattering with its own per-pixel cone.

        Raises:
            ValueError: An unknown mode, a sigma_px that is not a positive
                finite number (sigma_px = 0 would leave the bare TSC window,
                whose transform reaches Bragg scattering vectors), or a tol
                outside (0, 1) (tol >= 1 would switch the window off).
        """
        mode = str(mode).lower()
        if mode not in ("window", "cone"):
            raise ValueError("mode must be 'window' or 'cone'")
        sigma_px, tol = float(sigma_px), float(tol)
        if not (np.isfinite(sigma_px) and sigma_px > 0.0):
            raise ValueError(f"sigma_px must be a positive number of grid cells, got {sigma_px}")
        if not (0.0 < tol < 1.0):
            raise ValueError(f"tol must lie between 0 and 1 (exclusive), got {tol}")
        self._fwd_window = dict(mode=mode, sigma_px=sigma_px, tol=tol)

    def forward_window_params(self):
        """(h_y, h_z, sigma_y, sigma_z, Q_W^2) of the window in metres and 1/m^2,
        along lab y and z, from the beam (transmission) grid; None in cone mode.

        The kernels evaluate W~ on the lab components (Q_y, Q_z) of Q_perp (the
        beam runs along +x), while the grid's spacings du, dv belong to its axes
        e1, e2. create_beam sets e1 = +y, e2 = +z, so h_y = du, h_z = dv, and
        read_beam_metadata restores the stored basis (create_beam's for older
        files); a grid with e1 = +-z, e2 = +-y gets the two widths swapped here.

        Raises:
            ValueError: In window mode, if the beam grid's axes do not lie
                along lab y and z.
        """
        win = self._forward_window_grid()
        if win is None:
            return None
        h1, h2, s1, s2, qw2 = win
        e1 = np.asarray(self._beam_e1, dtype=np.float64)
        e2 = np.asarray(self._beam_e2, dtype=np.float64)
        if abs(abs(e1[1]) - 1.0) < 1e-6 and abs(abs(e2[2]) - 1.0) < 1e-6:
            return h1, h2, s1, s2, qw2
        if abs(abs(e1[2]) - 1.0) < 1e-6 and abs(abs(e2[1]) - 1.0) < 1e-6:
            return h2, h1, s2, s1, qw2
        raise ValueError(f"the forward window needs a beam grid whose axes lie along lab y and z; "
                         f"this beam has e1 = {e1.tolist()}, e2 = {e2.tolist()}. Use "
                         f"set_forward_window('cone') or rebuild the beam with create_beam")

    def _forward_window_grid(self):
        """(h_1, h_2, sigma_1, sigma_2, Q_W^2) of the window along the beam
        grid's own axes e1, e2 (metres, 1/m^2); None in cone mode."""
        cfg = getattr(self, "_fwd_window", None) or dict(mode="window", sigma_px=1.1, tol=1e-4)
        if cfg["mode"] != "window":
            return None
        hy = float(self._beam_du) * 1e-10
        hz = float(self._beam_dv) * 1e-10
        sy, sz = cfg["sigma_px"] * hy, cfg["sigma_px"] * hz
        qw2 = -2.0 * np.log(cfg["tol"]) / min(sy, sz) ** 2
        if min(hy, hz) < 2.5e-10 and not getattr(self, "_fwd_window_warned", False):
            # The window stands for the transmission grid's smoothing of the
            # atoms; on a grid finer than the interatomic spacing it reaches
            # Bragg scattering vectors (Q_W = 4.3/sigma), where the projection
            # behind the transmission term no longer holds.
            self._fwd_window_warned = True
            warnings.warn(f"forward window on a beam grid of {min(hy, hz) * 1e10:.2f} A reaches "
                          f"Q = {np.sqrt(qw2) * 1e-10:.2f} 1/A; it is meant for transmission grids coarser "
                          f"than the interatomic spacing (a few A to nm)")
        return hy, hz, sy, sz, qw2

    def _window_gaussian_filter(self, maps, xp):
        """The forward window's Gaussian, exactly, on beam-grid maps (..., NyB, NzB).

        Multiplies the 2D spectrum by exp(-(sigma_1^2 q_1^2 + sigma_2^2 q_2^2)/2)
        on the grid's own frequencies (periodic grid), so the result stays
        centred and nothing is truncated. Axis -2 runs along e1 and axis -1
        along e2, so the widths are taken along the grid's axes, whatever their
        lab directions. Returns float32 maps.
        """
        hy, hz, sy, sz, _ = self._forward_window_grid()
        nyb, nzb = int(maps.shape[-2]), int(maps.shape[-1])
        qy = 2.0 * np.pi * np.fft.fftfreq(nyb, d=hy)
        qz = 2.0 * np.pi * np.fft.fftfreq(nzb, d=hz)
        G = np.exp(-0.5 * (sy * sy * qy[:, None] ** 2 + sz * sz * qz[None, :] ** 2))
        G = xp.asarray(G.astype(np.float32))
        F = xp.fft.fft2(xp.asarray(maps, dtype=xp.float32), axes=(-2, -1))
        return xp.fft.ifft2(F * G, axes=(-2, -1)).real.astype(xp.float32)

    def _fresnel_far_geometry(self, detector, s_exit_A, du_A, dv_A, NyB, NzB, lam_A):
        """Pixel geometry for the Fresnel route, or None if a pixel is nearer than N h^2 / lambda.

        Returns dict(u, v, dz) per pixel (Angstrom): coordinates across the beam
        grid's axes and distance beyond the exit surface, plus whether the
        detector is a planar grid aligned with the beam grid (separable).
        """
        pix = detector.pixel_coordinates
        pix = pix.get() if (cp is not None and isinstance(pix, cp.ndarray)) else np.asarray(pix)
        pix = np.asarray(pix, dtype=np.float64)
        e1 = np.asarray(self._beam_e1, dtype=np.float64)
        e2 = np.asarray(self._beam_e2, dtype=np.float64)
        kh = np.asarray(self._direction, dtype=np.float64)
        kh = kh / np.linalg.norm(kh)
        u = e1 @ pix
        v = e2 @ pix
        dz = kh @ pix - float(s_exit_A)
        h = max(float(du_A), float(dv_A))
        z_as = max(int(NyB), int(NzB)) * h * h / float(lam_A)
        if not (float(dz.min()) >= z_as):
            return None
        Ny, Nz = (int(n) for n in detector.shape)
        U, V, D = u.reshape(Nz, Ny), v.reshape(Nz, Ny), dz.reshape(Nz, Ny)
        tol = 1e-6 * max(float(np.abs(u).max()), float(np.abs(v).max()), 1.0)
        sep = (float(np.abs(U - U[:1, :]).max()) < tol and float(np.abs(V - V[:, :1]).max()) < tol
               and float(D.max() - D.min()) < 1e-6 * float(D.mean()))
        return dict(u=U, v=V, dz=D, separable=bool(sep), z_as=z_as)

    def _fresnel_exit_to_pixels(self, E_exit, geo, du_A, dv_A, NyB, NzB, lam_A, use_gpu):
        """Fresnel integral of the exit envelope at each detector pixel (envelope convention).

        E(p) = du dv z_p / (i lambda R_p^2) exp(i k (R_p - z_p))
               sum_b E_exit(b) exp(i k r_b^2 / 2 z_p) exp(-i k r_b . r_p / z_p),
        R_p = (z_p^2 + r_p^2)^(1/2), without the carrier exp(i k z_p), like the
        angular-spectrum route. The pixel's own phase uses its exact distance
        (the paraxial r_p^2 / 2 z_p misses k z theta^4 / 8, 0.3 rad at 2.3 mrad
        and 1 m, which the coherent sum with the kinematic term would see);
        the integral keeps the Fresnel kernel, whose next term is
        k theta^3 r_b / 2, a few 1e-3 rad for sub-micrometre exit waves at
        several mrad. A warning is logged when that term, at the widest pixel
        that receives the field and the exit grid's corner (r_max, its largest
        |r_b|), exceeds 0.1 rad. Separable detectors use two matrix products
        for the sum over the exit grid, with the mean axial distance (the
        separability test holds every z_p to 1e-6 of it), and the pixel
        factor z_p exp(i k (R_p - z_p)) / (i lambda R_p^2) with each pixel's
        own z_p (it took the mean too until this was changed, which put
        k (z_p - z) theta^2 / 2 into a tilted detector's phase); others a
        tiled direct sum. Phases are formed in double.

        The sum over the sampled exit wave is periodic in angle, with period
        lambda/du along u and lambda/dv along v, so beyond the grid's Nyquist
        angle it would repeat the direct beam. Pixels whose direction lies
        outside the exit wave's band, |u/z_p| > lambda/(2 du) or
        |v/z_p| > lambda/(2 dv), therefore get exactly zero; until this was
        added they received those replicas.

        Returns complex64 (Nz, Ny).
        """
        xp_ = cp if (use_gpu and cp is not None) else np
        k = 2.0 * np.pi / float(lam_A)
        ub = (np.arange(int(NyB)) - self._beam_uc) * float(du_A)        # (NyB,), Angstrom
        vb = (np.arange(int(NzB)) - self._beam_vc) * float(dv_A)        # (NzB,)
        Eb = xp_.asarray(E_exit, dtype=xp_.complex128)                   # (NyB, NzB): axis 0 u, axis 1 v
        U, V, D = geo["u"], geo["v"], geo["dz"]
        Nz, Ny = U.shape
        # Pixels beyond the exit wave's band (the sum's replicas of the beam)
        out_band = ((np.abs(U / D) > float(lam_A) / (2.0 * float(du_A)))
                    | (np.abs(V / D) > float(lam_A) / (2.0 * float(dv_A))))
        if geo["separable"]:
            z = float(D.mean())
            up = U[0, :]                                                  # (Ny,)
            vp = V[:, 0]                                                  # (Nz,)
            chirp_b = np.exp(1j * np.mod(k * (ub[:, None] ** 2 + vb[None, :] ** 2) / (2 * z), 2 * np.pi))
            Au = np.exp(-1j * np.mod(k * np.outer(up, ub) / z, 2 * np.pi))  # (Ny, NyB)
            Av = np.exp(-1j * np.mod(k * np.outer(vp, vb) / z, 2 * np.pi))  # (Nz, NzB)
            M = Eb * xp_.asarray(chirp_b)
            F = xp_.asarray(Av) @ (xp_.asarray(Au) @ M).T                 # (Nz, Ny)
            # Pixel factor with each pixel's own axial distance z_p (D): the mean
            # would put k (z_p - z) theta^2 / 2 into the phase.
            r2 = U ** 2 + V ** 2
            Rp = np.sqrt(D * D + r2)
            out_phase = np.exp(1j * np.mod(k * r2 / (D + Rp), 2 * np.pi))        # k (R_p - z_p), stable
            pref = float(du_A) * float(dv_A) * D / (1j * float(lam_A) * Rp * Rp)
            E = F * xp_.asarray(pref * out_phase)
        else:
            UB, VB = np.meshgrid(ub, vb, indexing="ij")
            ubf, vbf = xp_.asarray(UB.ravel()), xp_.asarray(VB.ravel())
            Ebf = Eb.ravel()
            up, vp, zp = (xp_.asarray(a.ravel()) for a in (U, V, D))
            E = xp_.zeros(up.shape[0], dtype=xp_.complex128)
            tile = max(1, int(2 ** 24 // max(1, Ebf.shape[0])))
            for p0 in range(0, int(up.shape[0]), tile):
                p1 = min(int(up.shape[0]), p0 + tile)
                zz = zp[p0:p1, None]
                ph = k * ((ubf[None, :] ** 2 + vbf[None, :] ** 2) / (2 * zz)
                          - (ubf[None, :] * up[p0:p1, None] + vbf[None, :] * vp[p0:p1, None]) / zz)
                acc = (xp_.exp(1j * xp_.mod(ph, 2 * np.pi)) * Ebf[None, :]).sum(axis=1)
                pz = zp[p0:p1]
                r2 = up[p0:p1] ** 2 + vp[p0:p1] ** 2
                Rp = xp_.sqrt(pz * pz + r2)
                E[p0:p1] = acc * float(du_A) * float(dv_A) * pz / (1j * float(lam_A) * Rp * Rp) *                     xp_.exp(1j * xp_.mod(k * r2 / (pz + Rp), 2 * np.pi))
            E = E.reshape(Nz, Ny)
        n_out = int(out_band.sum())
        if n_out:
            E[xp_.asarray(out_band)] = 0.0
        self._log("normal", f"[transmission] Fresnel transform to the detector pixels "
                            f"({'separable' if geo['separable'] else 'direct'}; nearest pixel "
                            f"{float(D.min()):.3e} A >= N h^2/lambda = {geo['z_as']:.3e} A"
                            + (f"; {n_out} pixel(s) beyond the exit wave's band set to zero" if n_out else "")
                            + ")")
        if n_out < out_band.size:
            # Next term of the Fresnel kernel, k theta^3 r_b / 2, at the widest
            # pixel that receives the field and the exit grid's corner.
            theta = float((np.sqrt(U ** 2 + V ** 2) / D)[~out_band].max())
            r_max = float(np.hypot(np.abs(ub).max(), np.abs(vb).max()))
            err = 0.5 * k * theta ** 3 * r_max
            if err > 0.1:
                self._log("normal", f"[transmission] warning: the Fresnel route neglects k theta^3 r_max / 2 "
                                    f"= {err:.2g} rad at its widest pixel (theta = {theta * 1e3:.3g} mrad, "
                                    f"exit-grid half-diagonal r_max = {r_max:.4g} A); the transmitted field "
                                    f"is approximate there")
        E = E.get() if (cp is not None and isinstance(E, cp.ndarray)) else E
        return np.asarray(E, dtype=np.complex64)

    @staticmethod
    def _window_in_reach(xg, yg, zg, pos_m, k_global, qw2):
        """Can any pair of these pixels and atoms have Q_perp below the window cut-off?

        Conservative: for a pixel at r_p and atoms within rho of the origin,
        the pair direction's transverse part is at least
        (|r_p,perp| - rho) / (|r_p| + rho); +x beam, metres.
        """
        xp_ = cp if (cp is not None and isinstance(xg, cp.ndarray)) else np
        rho = float(xp_.linalg.norm(xp_.asarray(pos_m), axis=1).max()) if int(pos_m.shape[0]) else 0.0
        rperp = xp_.sqrt(xp_.asarray(yg) ** 2 + xp_.asarray(zg) ** 2)
        R = xp_.sqrt(xp_.asarray(xg) ** 2 + rperp ** 2)
        low = (rperp - rho) / (R + rho)
        return bool(float(low.min()) * k_global < np.sqrt(qw2))

    def _forward_removal_args(self, remove_forward):
        """Kernel mode (0 off, 1 cone, 2 window) and the window array for the CPU paths."""
        win = self.forward_window_params() if remove_forward else None
        if not remove_forward:
            return 0, np.zeros(5, dtype=np.float64)
        if win is None:
            return 1, np.zeros(5, dtype=np.float64)
        return 2, np.ascontiguousarray(np.asarray(win, dtype=np.float64))

    def set_phase_tolerance(self, phi_tol_rad: float):
        """
        Set the maximum phase error used to pick the series order N.
        Non-positive or invalid values fall back to 1e-3 rad.

        Args:
            phi_tol_rad (float): Maximum phase error per contribution, radians.
        """
        try:
            val = float(phi_tol_rad)
            if not (val > 0.0):
                val = 1e-3
        except Exception:
            val = 1e-3
        self._phase_tol_rad = val
        
    def _estimate_required_series_terms(self, a_max_m: float, R0_min_m: float, phi_tol_rad: float):
        """
        Smallest N for the series delta_r = R0 * (sqrt(1+t) - 1) such that the
        first omitted term keeps the phase error within tolerance:
        k * R0 * |C_{N+1}| * t_max^(N+1) <= phi_tol_rad.

        Args:
            a_max_m (float): Max atom distance from origin, meters.
            R0_min_m (float): Min detector pixel distance from origin, meters.
            phi_tol_rad (float): Max phase error, radians.

        Returns:
            dict: 'use_series' (bool), 'N' (int, terms to keep), 't_max'
            (float, worst-case |t|). use_series is False when t_max >= 1 or
            no N <= 32 meets the tolerance.
        """
        if getattr(self, "_wavelength", None) is None or self._wavelength <= 0.0:
            # No wavelength: fall back to EXACT
            return dict(use_series=False, N=0, t_max=float("inf"))

        k_val = 2.0 * np.pi / float(self._wavelength)  # rad/m

        if R0_min_m <= 0.0:
            return dict(use_series=False, N=0, t_max=float("inf"))

        # Worst-case |t| for sqrt(1+t) with |a| <= a_max: t = 2*rho + rho^2
        rho = float(a_max_m) / float(R0_min_m)
        t_max = 2.0 * rho + rho * rho

        # Convergence requires |t| < 1
        if not (t_max < 1.0):
            return dict(use_series=False, N=0, t_max=t_max)

        # Coefficients of sqrt(1+t) - 1: C1 = 1/2, Ck = C_{k-1} * (1/2 - (k-1)) / k
        Nmax = 32
        C = 0.5  # C1
        t = float(t_max)
        tk = t  # t^1

        # |Ck| * t^k for k = 1..Nmax
        coeff_pow = [(abs(C) * tk, 1)]  # (value, k)

        for k in range(2, Nmax + 1):
            num = 0.5 - (k - 1.0)
            C = C * (num / k)
            tk = tk * t
            coeff_pow.append((abs(C) * tk, k))

        use_series = False
        chosen_N = 0
        for N in range(1, Nmax):
            val, kpow = coeff_pow[N]  # term k = N+1, the first omitted
            err_r = R0_min_m * val
            err_phi = k_val * err_r
            if err_phi <= float(phi_tol_rad):
                use_series = True
                chosen_N = N  # keep exactly N terms
                break

        if not use_series:
            # Tolerance not met by Nmax terms: be conservative and use EXACT
            return dict(use_series=False, N=0, t_max=t_max)

        # Clamp
        if chosen_N < 1: chosen_N = 1
        if chosen_N > Nmax: chosen_N = Nmax

        return dict(use_series=True, N=chosen_N, t_max=t_max)
        
    def _require_forward_beam(self, k_vec=None):
        """Refuse a beam that is not along +x.

        Both interaction kernels take |k| from the x component alone
        (``fabsf(kx_atom[0])``) and the incident phase as k * x; ky and kz are
        accepted but never read.  ``create_beam`` forces +x, but ``load_beam``
        restores whatever the metadata holds, so a tilted beam would be treated
        as +x with no error.

        Args:
            k_vec (tuple or None): (kx, ky, kz) to test; the beam's own
                scalars when None.

        Raises:
            ValueError: If the beam is not (to 1e-6 relative) along +x.
        """
        kx, ky, kz = ((self._kx_scalar, self._ky_scalar, self._kz_scalar)
                      if k_vec is None else k_vec)
        kx, ky, kz = float(kx), float(ky), float(kz)
        if kx <= 0.0 or abs(ky) > 1e-6 * kx or abs(kz) > 1e-6 * kx:
            raise ValueError(
                "The scattering kernels assume a beam along +x (they take |k| "
                f"from kx and the incident phase as k*x); got k = ({kx:.4e}, "
                f"{ky:.4e}, {kz:.4e}) 1/m.  Rotate the sample and detector "
                "with the stage instead of tilting the beam.")

    def _select_series_mode_once(self, sample, detector, safety_t_thresh=0.5, verbose=True):
        """
        Pick the global mode (SERIES vs EXACT) and series order N from the
        sample extent and the closest detector pixel.  Both engines call it
        per run; set_speedups(distance_series=False) forces EXACT.

        Args:
            sample: Has dimensions (Lx, Ly, Lz) in Angstrom, centered at 0.
            detector: Has pixel_coordinates of shape (3, Ny*Nz) in Angstrom.
            safety_t_thresh (float): Use EXACT unless worst-case |t| is below it.
            verbose (bool): Log the chosen mode and N.

        Sets self._global_use_series and self._series_terms (the switch
        itself is self._distance_series). Uses self._phase_tol_rad (1e-3
        rad if unset).

        Returns:
            dict: mode ("series" / "exact"), N, t_max, R0_min_m, a_max_m.
        """
        # Sample half-diagonal radius (meters)
        dims_A = np.asarray(sample.dimensions, dtype=float)
        half_A = 0.5 * dims_A
        a_max_A = float(np.sqrt(np.sum(half_A**2)))
        a_max_m = a_max_A * 1e-10

        # Closest detector pixel distance (meters)
        pix = detector.pixel_coordinates
        if (cp is not None) and isinstance(pix, cp.ndarray):
            pix_cpu = pix.get()
        else:
            pix_cpu = np.asarray(pix)
        r2_min_A2 = float(np.min(np.sum(pix_cpu * pix_cpu, axis=0)))
        R0_min_m = (r2_min_A2 ** 0.5) * 1e-10

        phi_tol = float(getattr(self, "_phase_tol_rad", 1e-3))

        est = self._estimate_required_series_terms(a_max_m, R0_min_m, phi_tol)
        use_series = bool(est["use_series"])
        N_auto = int(est["N"])
        t_max = float(est["t_max"])

        # Reject marginal series
        if not (R0_min_m > 0.0) or not (t_max < safety_t_thresh):
            use_series = False
        if not bool(getattr(self, "_distance_series", True)):
            use_series = False

        self._global_use_series = use_series
        self._series_terms = (N_auto if (use_series and N_auto >= 1) else 1)

        info = dict(mode=("series" if use_series else "exact"), N=int(self._series_terms),
                    t_max=t_max, R0_min_m=R0_min_m, a_max_m=a_max_m)
        if verbose:
            self._log("verbose", f"[beam] |p - r|: {info['mode']}"
                                 + (f", {info['N']} terms" if use_series else "")
                                 + f" (t_max {t_max:.2e}, R0_min {R0_min_m:.3e} m)")
        return info

    @staticmethod
    def _morton_order_gpu(pos_g):
        """Z-order (Morton) permutation for atom positions on the device.

        Per-chunk local origins only help when each CHUNK_SIZE block is
        spatially compact; a randomly ordered list gives chunks that span the
        whole sample and no gain at all.

        Args:
            pos_g (cupy.ndarray): Shape (N, 3), float32, positions in metres.

        Returns:
            cupy.ndarray or None: int64 permutation, or None when the atoms
            are already in Morton order (sort and gather are then skipped).
        """
        n = int(pos_g.shape[0])
        if n < 2:
            return None
        lo = pos_g.min(axis=0)
        hi = pos_g.max(axis=0)
        span = cp.where(hi - lo > 0, hi - lo, cp.float32(1.0))
        # One fused kernel: quantise and interleave in registers, so the only
        # whole-array temporaries are the 8 B/atom code and argsort scratch.
        if beam._MORTON_KERNEL is None:
            beam._MORTON_KERNEL = cp.ElementwiseKernel(
                "float32 x, float32 y, float32 z, "
                "float32 lx, float32 ly, float32 lz, "
                "float32 sx, float32 sy, float32 sz",
                "uint64 code",
                r"""
                const float q = 2097151.0f;                 // (1 << 21) - 1
                unsigned long long a = (unsigned long long)((x - lx) / sx * q);
                unsigned long long b = (unsigned long long)((y - ly) / sy * q);
                unsigned long long c = (unsigned long long)((z - lz) / sz * q);
                #define SPREAD(v) \
                    v &= 0x1FFFFFull; \
                    v = (v | (v << 32)) & 0x1F00000000FFFFull; \
                    v = (v | (v << 16)) & 0x1F0000FF0000FFull; \
                    v = (v | (v << 8))  & 0x100F00F00F00F00Full; \
                    v = (v | (v << 4))  & 0x10C30C30C30C30C3ull; \
                    v = (v | (v << 2))  & 0x1249249249249249ull;
                SPREAD(a) SPREAD(b) SPREAD(c)
                #undef SPREAD
                code = a | (b << 1) | (c << 2);
                """,
                "mosaic_morton_code")
        code = beam._MORTON_KERNEL(
            pos_g[:, 0], pos_g[:, 1], pos_g[:, 2],
            lo[0], lo[1], lo[2], span[0], span[1], span[2])
        # Elementwise compare, not cp.diff: these are uint64, so a decreasing
        # step wraps to a large positive value, diff >= 0 then always holds,
        # and the sort (with it the local-origin scheme) is skipped.
        if bool((code[1:] >= code[:-1]).all()):
            return None
        return cp.argsort(code)

    @staticmethod
    def _chunk_origins_gpu(pos_m_g, chunk_size):
        """Per-chunk bounding-box centres and offsets relative to them.

        Origins are rounded to float32 before the offsets are formed, so the
        kernel sees exactly the value that was subtracted.

        Args:
            pos_m_g (cupy.ndarray): Shape (N, 3), float32, metres, already in
                kernel order.
            chunk_size (int): Kernel CHUNK_SIZE, i.e. atoms per origin.

        Returns:
            tuple: (off_g (N, 3) float32 offsets in metres,
                    org_g (nch * 3,) float32 origins in metres, raveled).
        """
        # Everything stays float32 and nothing of size N is duplicated.  The
        # origin is (min + max) / 2 of the float32 extrema, formed in float64
        # on the tiny (nch, 3) arrays and rounded once to float32; the offset
        # is a single correctly rounded float32 subtraction.  The partial last
        # chunk uses the bounding box of its real atoms.
        pos_m_g = cp.ascontiguousarray(pos_m_g, dtype=cp.float32)
        n = int(pos_m_g.shape[0])
        nch = (n + chunk_size - 1) // chunk_size
        nfull = n // chunk_size
        org = cp.empty((nch, 3), dtype=cp.float32)
        off = cp.empty_like(pos_m_g)
        if nfull:
            blk = pos_m_g[:nfull * chunk_size].reshape(nfull, chunk_size, 3)
            lo = blk.min(axis=1).astype(cp.float64)
            hi = blk.max(axis=1).astype(cp.float64)
            org[:nfull] = ((lo + hi) * 0.5).astype(cp.float32)
            cp.subtract(blk, org[:nfull, None, :],
                        out=off[:nfull * chunk_size].reshape(nfull, chunk_size, 3))
        if nfull < nch:
            rest = pos_m_g[nfull * chunk_size:]
            lo = rest.min(axis=0).astype(cp.float64)
            hi = rest.max(axis=0).astype(cp.float64)
            org[nfull] = ((lo + hi) * 0.5).astype(cp.float32)
            cp.subtract(rest, org[nfull][None, :], out=off[nfull * chunk_size:])
        return off, cp.ascontiguousarray(org.ravel())


    @staticmethod
    def _species_tables(spc, db_f0, f0_zero_lookup, anom_lookup):
        """Collapse per-atom species labels to codes plus per-species tables.

        The fast kernel takes the form-factor coefficients, anomalous term and
        f0(0) as per-species launch constants, so it needs one table row per
        species and an index per atom.

        Args:
            spc (numpy.ndarray): (N,) species labels, in kernel atom order.
            db_f0 (dict): element -> 11 Waasmaier-Kirfel coefficients.
            f0_zero_lookup (dict): element -> f0 at Q = 0.
            anom_lookup (dict): element -> complex f' - i f'' (anomalous_term).

        Returns:
            tuple: (code (N,) int32, wk (S, 11), f0z (S,), anom (S,) complex).
        """
        code, names = beam._species_codes(spc)
        wk, f0z, anom = beam._species_rows(names, db_f0, f0_zero_lookup,
                                           anom_lookup)
        return code.astype(np.int32), wk, f0z, anom

    @staticmethod
    def _species_codes(spc):
        """(code (N,) int32, names (S,)) with code[i] indexing names.

        Labels that fit one 64-bit word (the usual <U2 symbols) are factorized
        as integers, far faster than a sort-based unique over 1e8+ labels;
        anything wider falls back to np.unique.
        """
        spc = np.asarray(spc)
        if spc.dtype.kind != "U":
            spc = spc.astype(str)
        spc = np.ascontiguousarray(spc)
        if spc.dtype.itemsize == 8:
            code, keys = pd.factorize(spc.view(np.uint64))
            names = np.ascontiguousarray(np.asarray(keys, dtype=np.uint64)).view(spc.dtype)
        else:
            names, code = np.unique(spc, return_inverse=True)
        return code.astype(np.int32), names

    @staticmethod
    def _species_rows(names, db_f0, f0_zero_lookup, anom_lookup):
        """Per-species form-factor rows in the order of ``names``."""
        wk = np.zeros((names.size, 11), dtype=np.float64)
        f0z = np.zeros(names.size, dtype=np.float64)
        anom = np.zeros(names.size, dtype=np.complex128)
        for i, el in enumerate(names):
            el_s = str(el)
            p = db_f0.get(el_s)
            if p is not None:
                wk[i] = np.asarray(p, dtype=np.float64)
                f0z[i] = float(f0_zero_lookup.get(el_s, 0.0))
            anom[i] = complex(anom_lookup.get(el_s, 0.0 + 0.0j))
        return wk, f0z, anom

    @staticmethod
    def _cone_half_angle_min(xg, yg, zg, Ny, Nz):
        """Smallest half-angle (rad) of the per-pixel forward cone over the detector.

        The cone's Q_cut is half the pixel's diagonal in Q, from the right and
        upper neighbours (the left or lower one at the edge), the same
        definition the kernels use; here in float64 from the chord |u - u_n|,
        so that Q_cut / k is this half-angle. The general kernel forms Q_cut
        from the chord in FP32 too, but the fast kernel still forms it from
        1 - cos in FP32, which loses narrow cones (it rounds to zero below
        about 2.4e-4 rad), so _fast_scatter declines cones narrower than
        2.5e-3 rad on this value and leaves them to the general kernel.
        """
        xp = cp if (cp is not None and isinstance(xg, cp.ndarray)) else np
        P = xp.stack([xp.asarray(v, dtype=xp.float64).reshape(int(Nz), int(Ny)) for v in (xg, yg, zg)])
        U = P / xp.maximum(xp.sqrt((P * P).sum(axis=0)), 1e-300)[None]
        if int(Ny) > 1:
            Ur = xp.concatenate([U[:, :, 1:], U[:, :, -2:-1]], axis=2)
        else:
            Ur = U
        if int(Nz) > 1:
            Uu = xp.concatenate([U[:, 1:, :], U[:, -2:-1, :]], axis=1)
        else:
            Uu = U
        cr2 = ((U - Ur) ** 2).sum(axis=0)
        cu2 = ((U - Uu) ** 2).sum(axis=0)
        return float(0.5 * xp.sqrt(cr2 + cu2).min())

    def _fast_scatter(self, pos_m_g, amps_host, spc, db_f0, f0_zero_lookup,
                      anom_lookup, xg, yg, zg, dfield_gpu, Ny, Nz, k_global,
                      m_beams, analyser_kind, remove_forward, polarization,
                      decay, pol_rate, scatter_chunk, det_extent=None,
                      species_key=None):
        """Try the compile-time specialised fast kernel for one chunk.

        Every optional term is a compile-time constant there, and the series
        order, form-factor fit, register blocking and stream count are chosen
        from this geometry.  It declines anything it cannot represent exactly;
        nothing is written then and the caller runs the general kernel.
        ``spc`` is a per-atom label array, or a ``(codes, labels)`` pair as
        ``Sample.load_chunk_species(codes=True)`` returns it.

        Returns:
            bool: True if the chunk was scattered here.
        """
        if not getattr(self, "_use_fast_kernel", True):
            return False
        ok, why = applicable(m_beams, analyser_kind,
                                 getattr(self, "_global_use_series", True))
        if not ok:
            self._log("verbose", f"[beam] fast path declined: {why}")
            return False
        # The fast kernels have no forward window: in window mode they run
        # only when no atom-pixel pair of this chunk can reach it (then the
        # window is zero everywhere and no subtraction is needed), else the
        # general kernel takes the chunk.
        win = self.forward_window_params() if remove_forward else None
        if win is not None:
            if self._window_in_reach(xg, yg, zg, pos_m_g, float(k_global), win[4]):
                self._log("verbose", "[beam] fast path declined: forward window within reach")
                return False
            remove_forward = False
        # The per-pixel cone (remove_forward without the window) is tested here
        # in FP32 as dotv > 1 - Q_cut^2 / (2 k^2).  Below a cone half-angle of
        # about 2.5e-3 rad that threshold lies within a few ulps of 1, and below
        # about 2.4e-4 rad it rounds to 1, an empty cone (found 8 Dec).  The
        # general kernel tests Q^2 from the transverse components instead, so
        # such detectors go there.
        if remove_forward and self._cone_half_angle_min(xg, yg, zg, Ny, Nz) < 2.5e-3:
            self._log("verbose", "[beam] fast path declined: forward cone below FP32 resolution")
            return False

        # Species codes depend only on the chunk's label array, which a scan
        # re-reads unchanged every step, so they are cached by file identity.
        # The per-species rows depend on the energy and are cheap: rebuilt
        # every call.
        cache = self.__dict__.setdefault("_species_code_cache", {})
        hit = cache.get(species_key) if species_key is not None else None
        if isinstance(spc, tuple):
            # (codes, labels) straight from the sample: nothing to factorize
            code = np.asarray(spc[0]).astype(np.int32, copy=False)
            names = np.asarray(spc[1], dtype=str)
        elif hit is not None and hit[0].shape[0] == int(pos_m_g.shape[0]):
            code, names = hit
        else:
            code, names = self._species_codes(spc)
            if species_key is not None:
                if len(cache) >= 8:
                    cache.pop(next(iter(cache)))
                cache[species_key] = (code, names)
        wk, f0z, anom = self._species_rows(names, db_f0, f0_zero_lookup,
                                           anom_lookup)
        chunk = int(getattr(self, "_kernel_chunk_size", 128))
        # Use the tighter of the fast path's default tolerance and what
        # set_phase_tolerance() asked for, as the general kernel does.
        tol_user = float(getattr(self, "_phase_tol_rad", 1e-3))
        tol = min(float(getattr(self, "_kernel_phase_tol_rad", 1e-6)), tol_user)
        tol_f0 = float(getattr(self, "_kernel_f0_tol", 1e-7))
        phasor_fp64 = bool(getattr(self, "_kernel_phasor_fp64", True))
        kernel_opts = getattr(self, "_kernel_opts", None)   # see DEFAULT_OPTS (fast kernel section)
        n = int(pos_m_g.shape[0])
        if n == 0:
            return True

        # Fit every species up front: one first seen in a later sub-chunk
        # must not decline after earlier sub-chunks are accumulated.
        if det_extent is None:
            det_extent = detector_extent(xg, yg, zg)
        R0_min, dv_lo, dv_hi = det_extent
        radius = float(cp.linalg.norm(pos_m_g, axis=1).max())
        ok, worst, npan = check_f0_fit(
            wk, *fit_interval(dv_lo, dv_hi, radius, R0_min),
            float(k_global), tol_f0)
        if not ok:
            self._log("verbose",
                      f"[beam] fast path declined: f0 fit reaches {worst:.1e} "
                      f"> {tol_f0:.0e} over this detector ({npan} panels)")
            return False
        # Series truncation: with local origins (R0 >= 1 mm) the argument is
        # set by the ~nm chunk radius and cannot miss; without them it is set
        # by the sample radius, so run dispatch's test once here rather than
        # letting it decline mid-way through the sub-chunks.
        forced_origin = getattr(self, "_use_chunk_origins", None)
        if not (use_local_origins(radius, R0_min) if forced_origin is None else bool(forced_origin)):
            nser, ser_err = series_order(radius, R0_min, tol, float(k_global))
            if ser_err > max(tol, tol_user):
                self._log("verbose",
                          f"[beam] fast path declined: series error {ser_err:.1e} "
                          f"> {max(tol, tol_user):.0e} at order {nser} "
                          f"(R0_min={R0_min:.2e} m)")
                return False

        amps = amps_host[:, 0] if getattr(amps_host, "ndim", 1) > 1 else amps_host
        # Each launch is also held under the device's time cap (display
        # watchdog) from the live throughput estimate; the memory bound in
        # scatter_chunk still applies.
        timer = hardware.launch_timer("fast")
        # Launch partials meet in this float64 field and reach dfield_gpu once
        # per chunk, so the launch partition (memory and time bounds) does not
        # change the result.
        acc = cp.zeros(dfield_gpu.shape, cp.complex128)
        c0 = 0
        while c0 < n:
            step = scatter_chunk
            t_atoms = timer.atoms(Ny * Nz, chunk)
            if t_atoms is not None:
                step = max(chunk, min(scatter_chunk, t_atoms))
            # The Morton sort in dispatch runs through Thrust, and CuPy cannot
            # raise an allocation failure out of Thrust: the process aborts.
            # So the step is shrunk here, before dispatch, until its staging
            # fits what the device still has; the retry below stays as the
            # last resort for the allocations that do raise.
            try:
                room = hardware.device_governor().free_now()
                per_atom = hardware.bytes_per("scatter_device_staging") + 8.0
                while step > chunk and step * per_atom > 0.8 * room:
                    step = max(chunk, ((step // 2) // chunk) * chunk)
            except Exception:
                pass
            c1 = min(c0 + step, n)
            # dispatch accumulates species by species, so an allocation that
            # fails part-way leaves acc partly updated: keep a copy to restore
            # before retrying with a smaller sub-chunk.
            snap = acc.copy()
            sl = amps[c0:c1]
            if isinstance(sl, cp.ndarray):
                amp_g = cp.ascontiguousarray(sl.astype(cp.complex64))
            else:
                amp_g = cp.asarray(
                    np.ascontiguousarray(sl).astype(np.complex64))
            # No host-side hold on amp_g and no synchronize: CuPy's pool is
            # stream-ordered, and dispatch joins its side streams back into
            # this one before returning.
            try:
                handled = dispatch(
                    pos_m_g[c0:c1], amp_g, code[c0:c1], wk, f0z, anom,
                    xg, yg, zg, dfield_gpu, Ny, Nz, float(k_global),
                    polarization=bool(polarization), pol_rate=float(pol_rate),
                    decay=bool(decay), remove_forward=bool(remove_forward),
                    m_beams=m_beams, analyser_kind=analyser_kind,
                    use_series=getattr(self, "_global_use_series", True),
                    chunk=chunk, tol_rad=tol, det_extent=det_extent,
                    tol_f0=tol_f0, phasor_fp64=phasor_fp64, tol_decline=tol_user,
                    opts=kernel_opts, acc=acc,
                    pol_vec=(beam._polarization_state(self) if polarization else None),
                    origin=forced_origin, tune=bool(getattr(self, "_fast_autotune", True)))
            except cp.cuda.memory.OutOfMemoryError as exc:
                cp.cuda.Device().synchronize()
                acc[...] = snap
                del snap, amp_g
                cp.get_default_memory_pool().free_all_blocks()
                if scatter_chunk <= chunk:
                    raise RuntimeError("out of device memory even for one kernel chunk of atoms") from exc
                scatter_chunk = max(chunk, ((scatter_chunk // 2) // chunk) * chunk)
                self._log("normal", f"[beam] device out of memory; retrying with "
                                    f"{scatter_chunk:,} atoms per launch")
                continue
            del snap
            if not handled:            # cannot happen mid-way: checked above
                return False
            c0 = c1
        dfield_gpu += acc.astype(cp.complex64)
        return True

    def _fast_pass2_applicable(self, out_wave, analyser_kind):
        """(ok, reason): whether the dynamical pass 2 can run on mosaic_fast_multi."""
        if cp is None:
            return False, "cupy unavailable"
        if not getattr(self, "_fast_pass2", True):
            return False, "fast_pass2 switched off"
        if out_wave:
            return False, "outgoing wave (exit factors and Kossel branch only in the general kernel)"
        if int(analyser_kind) != 0:
            return False, "analyser enabled"
        if not getattr(self, "_global_use_series", True):
            return False, "exact (non-series) distance mode"
        return True, ""

    @staticmethod
    def _lattice_prepass(pos_A, amps_g, G_A, batch=2_000_000):
        """
        Channel amplitudes times their lattice phase, A_m exp(2 pi i g_m . r).

        g_m . r in float64 from the table positions (A) and the G that pass 1
        deposited (1/A), reduced modulo one cycle before the exponential.

        Returns:
            cupy.ndarray: (N, M) complex64.
        """
        G = np.asarray(G_A, np.float64).reshape(-1, 3)
        N = int(amps_g.shape[0])
        out = cp.empty((N, G.shape[0]), dtype=cp.complex64)
        Gt = cp.asarray(G.T)
        for a0 in range(0, N, int(batch)):
            a1 = min(N, a0 + int(batch))
            t = cp.asarray(pos_A[a0:a1], dtype=cp.float64) @ Gt
            t -= cp.rint(t)
            out[a0:a1] = (amps_g[a0:a1].astype(cp.complex128) * cp.exp(2j * np.pi * t)).astype(cp.complex64)
            del t
        return out

    def _fast_pass2_chunk(self, tbl, amps_g, G_A, k_global, xg, yg, zg, dfield, Ny, Nz,
                          remove_forward, polarization, decay, R0_min, tables, dirs=None,
                          info=None, batch=2_000_000):
        """
        Pass 2 of one chunk on mosaic_fast_multi.

        With lattice_prepass the channel amplitudes become A_m = E_m exp(2 pi
        i g_m . r) here (_lattice_prepass).  Channel carriers k_m = k x_hat +
        2 pi g_m as in the general kernel.  Launches are sized to the
        device's time cap and meet in a float64 field.

        Returns:
            bool: True if done; False (nothing written) when the kernel
            declines (|p - r| series above the phase tolerance).
        """
        db_f0, f0_zero_lookup, anom_lookup = tables
        N = int(tbl["N_total"])
        M = int(amps_g.shape[1])
        G = np.asarray(G_A, np.float64).reshape(M, 3)
        prepass = bool(getattr(self, "_fast_prepass", True))
        A = amps_g
        if prepass and np.any(G != 0.0):
            A = self._lattice_prepass(tbl["all_pos"], amps_g, G, batch)
        g_m = G * 1e10
        km = np.array([float(k_global), 0.0, 0.0])[None, :] + 2.0 * np.pi * g_m
        chan = np.zeros((M, 8))
        chan[:, 0:3] = km
        chan[:, 3] = 1.0 / np.linalg.norm(km, axis=1)
        chan[:, 4:7] = g_m
        pos_m_g = cp.asarray((np.asarray(tbl["all_pos"]) / 1e10).astype(np.float32))
        code, names = self._species_codes(tbl["all_spc"])
        wk, f0z, anom = self._species_rows(names, db_f0, f0_zero_lookup, anom_lookup)
        chunk = int(getattr(self, "_kernel_chunk_size", 128))
        tol_user = float(getattr(self, "_phase_tol_rad", 1e-3))
        tol = min(float(getattr(self, "_kernel_phase_tol_rad", 1e-6)), tol_user)
        opts = {"factor": bool(getattr(self, "_fast_chunk_factor", True)), "prepass": prepass,
                "acc_mode": int((getattr(self, "_kernel_opts", None) or {}).get("acc_mode", DEFAULT_OPTS["acc_mode"]))}
        pol_vec = beam._polarization_state(self) if polarization else None
        if dirs is None:
            dirs = sample_directions(xg, yg, zg)
        timer = hardware.launch_timer("fast_multi")
        acc = cp.zeros(dfield.shape, cp.complex128)
        c0 = 0
        while c0 < N:
            step = N - c0
            t_atoms = timer.atoms(Ny * Nz, chunk)
            if t_atoms is not None:
                step = max(chunk, min(step, t_atoms))
            c1 = min(N, c0 + step)
            ok = dispatch_multi(pos_m_g[c0:c1], A[c0:c1], code[c0:c1], wk, f0z, anom, chan,
                                xg, yg, zg, dfield, Ny, Nz, float(k_global),
                                polarization=bool(polarization), pol_vec=pol_vec, decay=bool(decay),
                                remove_forward=bool(remove_forward), chunk=chunk, tol_rad=tol,
                                tol_decline=tol_user,
                                tol_factor=float(getattr(self, "_kernel_factor_tol", 1e-6)),
                                phasor_fp64=bool(getattr(self, "_kernel_phasor_fp64", True)),
                                origin=getattr(self, "_use_chunk_origins", None),
                                tune=bool(getattr(self, "_fast_autotune", True)), opts=opts,
                                det_extent=(float(R0_min), 0.0, 0.0), acc=acc, dirs_sample=dirs, info=info)
            if not ok:
                return False
            c0 = c1
        dfield += acc.astype(cp.complex64)
        return True

    def _scatter_subchunk_size(self, M=1, resident_bytes=0, concurrency=1):
        """Atoms per scatter sub-chunk, so the per-atom staging fits in memory.

        Budget ~150 transient device bytes per atom (sorted positions, Morton
        scratch, offsets, form-factor tables, k vectors) plus 8 B x M for the
        amplitude slice.  Counting resident arrays alone under-estimates this
        by ~3x and over-commits the device.

        Args:
            M (int): beam channels (amplitude columns).
            resident_bytes (int): what the caller already holds for the whole
                chunk while sub-chunks stream, so it is not counted twice.
            concurrency (int): sub-chunks that may be staged at once (one per
                stream); each gets an equal share of the device budget.

        Returns:
            int: atoms per sub-chunk, a multiple of the kernel CHUNK_SIZE.
            The kernel indexes chunk origins launch-locally, so a sub-chunk
            not starting on a CHUNK_SIZE boundary reads a neighbour's origin.
        """
        chunk = int(getattr(self, "_kernel_chunk_size", 128))
        if getattr(self, "_scatter_chunk_override", None):
            n = int(self._scatter_chunk_override)
        else:
            n = hardware.scatter_subchunk_atoms(M, resident_bytes, concurrency=concurrency)
        return max(chunk, (n // chunk) * chunk)

    def _stage_general_subchunk(self, pos_sub, spc_sub, amp_rows, use_origins,
                                chunk_size, db_f0, f0_zero_lookup, anom_lookup,
                                k_in):
        """Stage one scatter sub-chunk for the general kernel.

        The Z-order sort, local origins, form-factor tables, k vectors and
        amplitude slice are all built here, sized to the sub-chunk, so the
        device-memory bound holds.

        Args:
            pos_sub (cupy.ndarray): (n, 3) float32 absolute positions, metres.
            spc_sub (numpy.ndarray): (n,) species labels, same order.
            amp_rows (numpy.ndarray): (n, M) incident amplitudes, same order.
            use_origins (bool): Sort and use per-CHUNK_SIZE local origins.
            chunk_size (int): Kernel CHUNK_SIZE.
            k_in (tuple): (kx, ky, kz) in 1/m.

        Returns:
            dict: device arrays keyed n, px, py, pz, kx, ky, kz, f0p, f0z,
            anom, amp, org.  ``org`` starts at this sub-chunk's first chunk,
            which the kernel's launch-local ``base / CHUNK`` index expects.
        """
        order_g = self._morton_order_gpu(pos_sub) if use_origins else None
        if order_g is not None:
            pos_sub = pos_sub[order_g]
            order_np = cp.asnumpy(order_g)
            del order_g
            spc_sub = spc_sub[order_np]
            amp_rows = amp_rows[order_np]
        if use_origins:
            off_g, org_d = self._chunk_origins_gpu(pos_sub, chunk_size)
        else:
            off_g, org_d = pos_sub, cp.zeros((3,), dtype=cp.float32)
        n = int(off_g.shape[0])
        px = cp.ascontiguousarray(off_g[:, 0])
        py = cp.ascontiguousarray(off_g[:, 1])
        pz = cp.ascontiguousarray(off_g[:, 2])
        del off_g, pos_sub

        f0p_host = np.zeros((n, 11), dtype=np.float32)
        f0z_host = np.zeros(n, dtype=np.float32)
        anom_host = np.zeros(n, dtype=np.complex64)
        for el in np.unique(spc_sub):
            el_s = str(el)
            mask_np = (spc_sub == el_s)
            f0p = db_f0.get(el_s)
            if f0p is not None:
                f0p_host[mask_np] = f0p
                f0z_host[mask_np] = f0_zero_lookup.get(el_s, 0.0)
            if el_s in anom_lookup:
                anom_host[mask_np] = anom_lookup[el_s]
        kx, ky, kz = (cp.full((n,), kc, dtype=cp.float32) for kc in k_in)
        if isinstance(amp_rows, cp.ndarray):          # already on the device
            amp_d = cp.ascontiguousarray(amp_rows.reshape(-1))
        else:
            amp_d = cp.asarray(np.ascontiguousarray(amp_rows).reshape(-1))
        return dict(n=n, px=px, py=py, pz=pz, kx=kx, ky=ky, kz=kz,
                    f0p=cp.asarray(f0p_host), f0z=cp.asarray(f0z_host),
                    anom=cp.asarray(anom_host), amp=amp_d, org=org_d)

    def _origin_policy(self, pos_m_g, R0_min):
        """Decide whether per-chunk local origins should be used.

        The shift helps in the far field and the Fresnel zone but hurts in
        the extreme near field, and the failure tracks the ABSOLUTE camera
        length, not just the geometric ratio: the double-float prologue that
        resolves |r0| is itself evaluated against a small R0.  Both
        conditions therefore have to hold.

        Args:
            pos_m_g (cupy.ndarray): Shape (N, 3), float32, metres.
            R0_min (float): Smallest sample-to-pixel distance in metres.

        Returns:
            tuple: (enabled (bool), eps_geom (float) = L_sample / R0_min).
        """
        forced = getattr(self, "_use_chunk_origins", None)
        L_s = float(cp.linalg.norm(pos_m_g, axis=1).max())   # policy input,
        # not a phase: float32 is plenty
        eps_geom = L_s / R0_min if R0_min > 0 else float("inf")
        if forced is not None:
            return bool(forced), eps_geom
        return (eps_geom <= 1e-2 and R0_min >= 1e-3), eps_geom

    def build_interaction_kernel(self, series_terms: int | None = None,
                                 force_mode: str | None = None,
                                 m_beams: int = 1,
                                 out_wave: bool = False,
                                 ow_nf: int = 1,
                                 ow_kossel: bool = False,
                                 lattice_pre: bool = False,
                                 pixel_phasor: bool = False,
                                 forward_window: bool = False):
        """
        Build and cache the FP32-only kinematic interaction CUDA kernel.

        Args:
            series_terms (int or None): Terms in the sqrt(1+t)-1 expansion,
                clamped to [1, 32]. None uses self._series_terms.
            force_mode (str or None): "series" or "exact"; None uses
                self._global_use_series.
            m_beams (int): Beam channels per atom compiled into the kernel.
            out_wave (bool): Compile the outgoing-distorted-wave variant
                (per-atom exit factor, Kossel branch); it takes five extra
                launch arguments (see atomic_scattering_dynamical).
            ow_nf (int): Face pairs compiled into the out_wave kernel (1-3).
            ow_kossel (bool): Compile the Kossel branch.
            lattice_pre (bool): The channel amplitudes carry exp(2 pi i g_m . r)
                (_lattice_prepass); the kernel skips its own lattice phase and
                uses g_m in the scattering vectors only.
            pixel_phasor (bool): The base phasor exp(i k R0) is a launch
                argument after chunk_org, one complex64 per pixel from
                pixel_phasor() (R0 in double), as in the fast kernels, so
                chunks of one pass may run on either kernel.  False forms it
                from an fp32 R0 (the absolute pixel phase is then off by up
                to k ulp(R0), random at metre distances) with the old
                argument list.
            forward_window (bool): Compile the smooth forward window
                (set_forward_window) into the remove_forward branch of the
                single-beam kernel, when the beam is in window mode. Only the
                kinematic entry point (interact_beam_gpu, with remove_forward)
                asks for it; the dynamical engine never does, so its kernels
                remove the forward scattering with the per-pixel cone. The
                window parameters are evaluated only when it is asked for.

        Returns:
            cupy.RawKernel: Compiled interaction kernel.

        Note:
            Analyser parameters are launch arguments: apply_analyser (0/1),
            analyser_kind (0=off, 1=top_hat, 2=darwin), centre_dir (unit
            vector, origin -> detector centre), accept_angle_rad and
            darwin_halfwidth_rad.  Each event's amplitude is scaled by
                - top_hat: 1 within accept_angle_rad of centre_dir, else 0
                - darwin: 1 / (1 + (delta / darwin_halfwidth_rad)^2)
        """
        if cp is None:
            raise RuntimeError("CuPy is required for GPU scattering kernels.")

        if series_terms is None:
            N = int(getattr(self, "_series_terms", 2))
        else:
            N = int(series_terms)
        if N < 1: N = 1
        if N > 32: N = 32

        if force_mode is not None:
            use_series = (str(force_mode).lower() == "series")
        else:
            use_series = bool(getattr(self, "_global_use_series", True))

        global_use_series = 1 if use_series else 0

        M_compile = int(max(1, m_beams))

        # Launch-tuning knobs: scheduling only.  None change the arithmetic
        # or its order, so results are bit-identical across settings.
        n_pro      = int(getattr(self, "_kernel_n_pro", 8))
        pro_mode   = int(getattr(self, "_kernel_pro_mode", 1))
        stage_c    = int(bool(getattr(self, "_kernel_stage_c", False)))
        # Stage C factors one species' amplitude out of the atom loop using
        # channel 0 only; the multi-beam path needs per-channel factors.
        if M_compile > 1:
            stage_c = 0
        ow = int(bool(out_wave))
        ow_nf_c = int(min(3, max(1, ow_nf))) if ow else 1
        ow_k_c = int(bool(ow_kossel)) if ow else 0
        lat_pre = int(bool(lattice_pre))
        pix_phz = int(bool(pixel_phasor))
        if ow:
            stage_c = 0
        chunk_size = int(getattr(self, "_kernel_chunk_size", 128))
        unroll     = int(getattr(self, "_kernel_unroll", 4))
        maxreg     = getattr(self, "_kernel_maxreg", None)

        # Polarization: with an explicit vector or degree on the beam they are
        # compiled in; otherwise the kernel derives the degree and axis from
        # its runtime pol_perp_rate argument (see polarization_from_rate).
        # Either way the launch signature the dynamical path shares is
        # unchanged.
        pol_explicit = int(getattr(self, "_pol_direction", None) is not None
                           or getattr(self, "_pol_degree", None) is not None)
        pol_deg, pol_ex, pol_ey, pol_ez = (float(np.float32(v))
                                            for v in beam._polarization_state(self))
        if not pol_explicit:
            pol_deg, pol_ex, pol_ey, pol_ez = 0.0, 0.0, 0.0, 0.0

        # Smooth forward window (set_forward_window): compiled in only when the
        # kinematic entry point asks for it (forward_window), and only into the
        # single-beam kernel; the dynamical engine's kernels, single- and
        # multi-beam, keep the per-pixel cone.
        win = (self.forward_window_params()
               if (forward_window and hasattr(self, "_beam_du")) else None)
        fwd_win = int(win is not None and M_compile == 1 and not ow)
        if win is not None and not fwd_win:
            warnings.warn("set_forward_window('window') applies to the single-beam kinematic kernel; "
                          "this multi-beam / outgoing-wave kernel keeps its own forward handling")
        w_hy, w_hz, w_sy, w_sz, w_qw2 = (float(np.float32(v)) for v in (win if fwd_win else (0, 0, 0, 0, 0)))
        # Cache by (N, mode, M, tuning, polarization, window)
        if not hasattr(self, "_interaction_kernel_cache"):
            self._interaction_kernel_cache = {}
        key = ("v4_polvec", N, global_use_series, M_compile,
               chunk_size, unroll, maxreg, n_pro, pro_mode, stage_c,
               pol_explicit, pol_deg, pol_ex, pol_ey, pol_ez, ow, ow_nf_c, ow_k_c, lat_pre, pix_phz,
               fwd_win, w_hy, w_hz, w_sy, w_sz, w_qw2)
        if key in self._interaction_kernel_cache:
            return self._interaction_kernel_cache[key]

        _cuda_source = r'''
        #ifndef __CUDACC_RTC__
        #include <math.h>
        #endif

        // Compile-time settings
        #ifndef N_SERIES
        #define N_SERIES 2
        #endif
        #if N_SERIES < 1
        #undef N_SERIES
        #define N_SERIES 1
        #endif
        #if N_SERIES > 32
        #undef N_SERIES
        #define N_SERIES 32
        #endif

        #ifndef GLOBAL_USE_SERIES
        #define GLOBAL_USE_SERIES 1
        #endif

        #ifndef LATTICE_PRE
        #define LATTICE_PRE 0
        #endif

        #ifndef PIX_PHASOR
        #define PIX_PHASOR 0
        #endif

        // Binomial terms used by the per-chunk origin prologue (k>=2 only;
        // the k=1 term is carried exactly in double-float).
        #ifndef N_PRO
        #define N_PRO 8
        #endif

        // 1 = exact algebraic dR (default), 2 = binomial series.
        #ifndef PROLOGUE_MODE
        #define PROLOGUE_MODE 1
        #endif

        // Stage C: factor the amplitude terms out of the atom loop.  OFF by
        // default; 0 is bit-identical to the unfactored form.
        #ifndef STAGE_C
        #define STAGE_C 0
        #endif

        // Outgoing distorted wave (exit refraction/absorption per atom, and an
        // optional two-beam Kossel branch).  0 compiles the plain
        // free-space emission and the original launch signature.
        #ifndef OUT_WAVE
        #define OUT_WAVE 0
        #endif
        // face pairs (1..3) and Kossel branch compiled into the OUT_WAVE kernel
        #ifndef OW_NF
        #define OW_NF 1
        #endif
        #ifndef OW_KOSSEL
        #define OW_KOSSEL 0
        #endif

        // M_BEAMS_COMPILE is the per-atom amplitude vector length.  M=1
        // reproduces the kinematic kernel bit-identically (the lattice-phase
        // factor is 1 for the forward beam).
        #ifndef M_BEAMS_COMPILE
        #define M_BEAMS_COMPILE 1
        #endif
        #if M_BEAMS_COMPILE < 1
        #undef M_BEAMS_COMPILE
        #define M_BEAMS_COMPILE 1
        #endif

        #ifndef CHUNK_SIZE
        #define CHUNK_SIZE 128
        #endif
        #ifndef UNROLL_ATOMS
        #define UNROLL_ATOMS 4
        #endif

        // Split constants for robust FP32 argument reduction
        #define TWOPI_H 6.2831854820251465f
        #define TWOPI_L -1.748455531469517e-07f
        #define INV_TWOPI_H 0.15915493667125702f
        #define PI_H 3.1415927410125732f

        extern "C" {

        __device__ __forceinline__ void two_prod_fma(float a, float b, float& p, float& e)
        {
            p = a * b;
            e = fmaf(a, b, -p);
        }

        // FP32-robust sincos(2*pi * g . r_a).  g.r_a can reach ~1e7 cycles
        // for sample-scale crystals, so each product is split exactly with
        // two_prod_fma, the high parts are two-summed, the total is reduced
        // modulo one cycle, and the fraction is scaled by the TWOPI_H/TWOPI_L
        // split before __sincosf (|arg| <= pi).  For g = 0 this returns
        // exactly (sn=0, cs=1), keeping M=1 bit-identical to kinematic.
        __device__ __forceinline__ void sincos_2pi_dot_g_r(
            float gx, float gy, float gz,
            float ax, float ay, float az,
            float& sn, float& cs)
        {
            // exact-split component products
            float hx, lx; two_prod_fma(gx, ax, hx, lx);
            float hy, ly; two_prod_fma(gy, ay, hy, ly);
            float hz, lz; two_prod_fma(gz, az, hz, lz);

            // two-sum the high parts
            float s1 = hx + hy;
            float bb = s1 - hx;
            float e1 = (hx - (s1 - bb)) + (hy - bb);

            float s2 = s1 + hz;
            bb = s2 - s1;
            float e2 = (s1 - (s2 - bb)) + (hz - bb);

            // total = s2 (high) + low (small)
            float low = e1 + e2 + lx + ly + lz;

            // reduce modulo 1 cycle
            float q = nearbyintf(s2 + low);
            float frac = (s2 - q) + low;          // |frac| <= 0.5 cycles

            // scale by the 2*pi double-split; |arg| <= pi is accurate for __sincosf
            float arg = fmaf(frac, TWOPI_H, frac * TWOPI_L);
            __sincosf(arg, &sn, &cs);
        }

        // Robust sincos of (k*s) with FP32-only modulo-2pi reduction
        __device__ __forceinline__ void sincos_k_times_reduced(float k, float s, float& sn, float& cs)
        {
            float xh, xl;
            two_prod_fma(k, s, xh, xl);

            float q = nearbyintf(fmaf(xh, INV_TWOPI_H, xl * INV_TWOPI_H));

            float r = fmaf(-q, TWOPI_H, xh);
            r = fmaf(-q, TWOPI_L, r);
            r = r + xl;

            if (r > PI_H)       r = fmaf(-1.0f, TWOPI_H, r);
            else if (r < -PI_H) r = fmaf( 1.0f, TWOPI_H, r);

            __sincosf(r, &sn, &cs);
        }

        // ---- double-float (unevaluated fp32 pair) helpers -----------------
        // FP32 throughout; none of this emits an FP64 instruction.
        __device__ __forceinline__ void two_sum(float a, float b, float& s, float& e)
        {
            s = a + b;
            float bb = s - a;
            e = (a - (s - bb)) + (b - bb);
        }

        // Exact dot product of two fp32 vectors as an unevaluated hi+lo pair.
        __device__ __forceinline__ void df_dot3(
            float ax, float ay, float az, float bx, float by, float bz,
            float& hi, float& lo)
        {
            float hx, lx; two_prod_fma(ax, bx, hx, lx);
            float hy, ly; two_prod_fma(ay, by, hy, ly);
            float hz, lz; two_prod_fma(az, bz, hz, lz);
            float s1, e1; two_sum(hx, hy, s1, e1);
            float s2, e2; two_sum(s1, hz, s2, e2);
            hi = s2;
            lo = ((e1 + e2) + (lx + ly)) + lz;
        }

        // As sincos_k_times_reduced with a double-float argument.  Requires a
        // normalised pair (|s_lo| << |s_hi|*eps): a large s_lo pushes the
        // reduced argument outside __sincosf's accurate range.
        __device__ __forceinline__ void sincos_k_times_reduced_dd(
            float k, float s_hi, float s_lo, float& sn, float& cs)
        {
            float xh, xl;
            two_prod_fma(k, s_hi, xh, xl);
            xl = fmaf(k, s_lo, xl);

            float q = nearbyintf(fmaf(xh, INV_TWOPI_H, xl * INV_TWOPI_H));
            float r = fmaf(-q, TWOPI_H, xh);
            r = fmaf(-q, TWOPI_L, r);
            r = r + xl;

            if (r > PI_H)       r = fmaf(-1.0f, TWOPI_H, r);
            else if (r < -PI_H) r = fmaf( 1.0f, TWOPI_H, r);
            __sincosf(r, &sn, &cs);
        }

        // Waasmaier-Kirfel f0(Q)
        __device__ __forceinline__ float get_f0_from_params(float Q_val, const float* params)
        {
            const float PI_F   = 3.14159265358979323846f;
            const float K_SCALE= 0.25f * 1.0e-10f / PI_F;  // Q[m^-1] -> s[Angstrom^-1]
            float s  = K_SCALE * Q_val;
            float ss = s * s;

            float f0 = params[5];
            #pragma unroll
            for (int i = 0; i < 5; i++) {
                float ai = params[i];
                float bi = params[6 + i];
                f0 += ai * __expf(-bi * ss);
            }
            return f0;
        }

        // Smooth forward window (set_forward_window): W~(Q_perp) of the
        // transmission grid's deposition kernel, TSC x Gaussian, compiled in
        // with FWD_WINDOW=1 as WIN_HY, WIN_HZ (grid steps, m), WIN_SY, WIN_SZ
        // (Gaussian widths, m) and WIN_QW2 (cut-off, 1/m^2).
        #ifndef FWD_WINDOW
        #define FWD_WINDOW 0
        #endif
        #if FWD_WINDOW
        __device__ __forceinline__ float mosaic_sinc3f(float x)
        {
            const float s = (fabsf(x) < 1.0e-3f) ? (1.0f - x * x * (1.0f / 6.0f)) : (sinf(x) / x);
            return s * s * s;
        }
        __device__ __forceinline__ float fwd_window_w(float wq_y, float wq_z)
        {
            const float qp2 = fmaf(wq_y, wq_y, wq_z * wq_z);
            if (!(qp2 < WIN_QW2)) return 0.0f;
            return mosaic_sinc3f(0.5f * wq_y * WIN_HY) * mosaic_sinc3f(0.5f * wq_z * WIN_HZ)
                 * __expf(-0.5f * (WIN_SY * WIN_SY * wq_y * wq_y + WIN_SZ * WIN_SZ * wq_z * wq_z));
        }
        #endif

        // Series for sqrt(1+t) - 1 to N terms.  The repeated-power form is
        // deliberate: C1 = 1/2, so 0.5f*t is exact and the remaining terms
        // enter as fma corrections.  A Horner form rounds an intermediate
        // near 0.5 and again on the final *t, which is ~10x worse at |t|~1e-7.
        __device__ __forceinline__ float sqrt1pm1_series(float t)
        {
            float coeff = 0.5f;  // C1
            float tk    = t;     // t^1
            float poly  = coeff * tk;

            #pragma unroll
            for (int k = 2; k <= N_SERIES; ++k) {
                float kf  = (float)k;
                float num = 0.5f - (kf - 1.0f);
                coeff = coeff * (num / kf);
                tk = tk * t;
                poly = fmaf(coeff, tk, poly);
            }
            return poly;
        }

#if OUT_WAVE
        // Channel sum of one atom into one outgoing branch with wavevector
        // k r_hat - S (S = 0 for the direct wave, 2 pi g' for a Kossel
        // branch): channel m scatters k_m into it with Q_m = |k r_hat - S - k_m|.
        // A channel with Q_m^2 < qfw2 is a forward channel of the averaged
        // crystal; the outgoing distorted wave carries its content, so it is
        // skipped.  cgm/sgm hold exp(2 pi i g_m . r_a) per channel.
        __device__ __forceinline__ float2 ow_chan_sum(
            float rhx, float rhy, float rhz,
            float shx, float shy, float shz,
            float k_global,
            const float* __restrict__ g_vecs_in,
            const float* param_ptr, float2 anm, float f0z,
            const float2* amp, const float* cgm, const float* sgm,
            int remove_forward, float Q_cut, float qfw2,
            int apply_polarization, float p_pol,
            float e_px, float e_py, float e_pz)
        {
            float re = 0.0f, im = 0.0f;
            const float kox = k_global * rhx - shx;
            const float koy = k_global * rhy - shy;
            const float koz = k_global * rhz - shz;
            const float kon = sqrtf(fmaf(koz, koz, fmaf(koy, koy, kox * kox)));
            const float ikon = (kon > 0.0f) ? (1.0f / kon) : 0.0f;
            const float ox_ = kox * ikon, oy_ = koy * ikon, oz_ = koz * ikon;
            #pragma unroll
            for (int m = 0; m < M_BEAMS_COMPILE; ++m) {
                const float Gx = TWOPI_H * g_vecs_in[m*3 + 0];
                const float Gy = TWOPI_H * g_vecs_in[m*3 + 1];
                const float Gz = TWOPI_H * g_vecs_in[m*3 + 2];
                const float kmx = k_global + Gx, kmy = Gy, kmz = Gz;
                const float qmx = kox - kmx, qmy = koy - kmy, qmz = koz - kmz;
                const float Qm2 = fmaf(qmz, qmz, fmaf(qmy, qmy, qmx * qmx));
                if (Qm2 < qfw2) continue;
                const float Q_m = sqrtf(fmaxf(Qm2, 0.0f));
                float2 s_m;
                s_m.x = get_f0_from_params(Q_m, param_ptr) + anm.x;
                s_m.y = anm.y;
                if (m == 0 && remove_forward && (Q_m < Q_cut)) {
                    s_m.x -= (f0z + anm.x);
                    s_m.y -= anm.y;
                }
                if (apply_polarization) {
                    const float kmn = sqrtf(fmaf(kmz, kmz, fmaf(kmy, kmy, kmx * kmx)));
                    const float inv_kmn = (kmn > 0.0f) ? (1.0f / kmn) : 0.0f;
                    const float cm = (kmx * ox_ + kmy * oy_ + kmz * oz_) * inv_kmn;
                    const float cx_ = e_py * oz_ - e_pz * oy_;
                    const float cy_ = e_pz * ox_ - e_px * oz_;
                    const float cz_ = e_px * oy_ - e_py * ox_;
                    const float s2_ = fmaf(cz_, cz_, fmaf(cy_, cy_, cx_ * cx_));
                    float P = fmaf(0.5f * (1.0f - p_pol), 1.0f + cm * cm, p_pol * s2_);
                    P = fminf(1.0f, fmaxf(0.0f, P));
                    const float sc = (P > 0.0f) ? (P * rsqrtf(P)) : 0.0f;
                    s_m.x *= sc; s_m.y *= sc;
                }
                const float2 Eg = amp[m];
                const float er = Eg.x * cgm[m] - Eg.y * sgm[m];
                const float ei = Eg.x * sgm[m] + Eg.y * cgm[m];
                re += er * s_m.x - ei * s_m.y;
                im += er * s_m.y + ei * s_m.x;
            }
            return make_float2(re, im);
        }
#endif

        // analyser_kind: 0=off, 1=top_hat, 2=darwin
        // g_vecs_in: (M_BEAMS_COMPILE * 3) floats in 1/m, the reciprocal-
        // lattice vectors for the per-atom M-channel coherent sum (Eq. 13 of
        // the dynamical-method plan).  M=1 with g=0 is bit-identical to the
        // kinematic case.  initial_amp has length nAtoms * M_BEAMS_COMPILE,
        // indexed as initial_amp[a * M + m].
        __global__ void interaction_kernal(
            const int   nAtoms,
            const float* __restrict__ kx_atom,
            const float* __restrict__ ky_atom,
            const float* __restrict__ kz_atom,
            const float* __restrict__ px,   // atom positions in meters
            const float* __restrict__ py,
            const float* __restrict__ pz,
            const float2* __restrict__ initial_amp,  // (nAtoms * M) interleaved
            const float2* __restrict__ scattering_anom,
            const float*  __restrict__ f0_params,
            const float*  __restrict__ f0_zero,
            const float* __restrict__ x_coords,  // detector coords in meters
            const float* __restrict__ y_coords,
            const float* __restrict__ z_coords,
            float2*      __restrict__ detector_field,
            const int    Ny,
            const int    Nz,
            const int    remove_forward,
            const int    apply_polarization,
            const int    apply_spherical_decay,
            const float  pol_perp_rate,   // rho; ignored when POL_EXPLICIT compiles the vector in
            const int    apply_analyser,
            const int    analyser_kind,
            const float  centre_x, const float centre_y, const float centre_z,
            const float  accept_angle_rad,
            const float  darwin_halfwidth_rad,
            const float* __restrict__ g_vecs_in,  // (M * 3) floats in 1/m
            const int    apply_origin,            // 0 = legacy single origin
            const float* __restrict__ chunk_org   // (nChunks * 3) floats, m
#if PIX_PHASOR
            , const float2* __restrict__ pix_phasor   // exp(i k R0) per pixel, R0 in double
#endif
#if OUT_WAVE
            // Outgoing distorted wave.  ow_face: 3 face-pair unit normals
            // (lab).  ow_pixf, per pixel and face pair, 7 floats: exit side
            // (+1 / -1 / 0 = none), exit-plane coordinate n.r (m),
            // 1/gamma, kappa (re, im, 1/m), Fresnel t (re, im); the factor is
            // t exp(i kappa d), d the depth below the exit plane.  ow_pixb,
            // per pixel, 18 floats of the Kossel branch on face pair 0:
            // on, g' (1/m, no 2 pi), lambda_1, lambda_2 (1/m), zeta_1,
            // zeta_2 (m), a_1, a_2, b_1, b_2; A_0 = sum a_j e^{lambda_j (d - zeta_j)},
            // A_g likewise with b_j.
            , const int    ow_nf
            , const float* __restrict__ ow_face
            , const float* __restrict__ ow_pixf
            , const float  ow_qfw2
            , const float* __restrict__ ow_pixb
#endif
            )
        {
            const float rE_F = 2.81794092e-15f;

            // Degree p and unit vector e of the linear polarization: compiled
            // in, or from rho (>= 0.5: along y, else along z; see
            // polarization_from_rate).
#if POL_EXPLICIT
            const float p_pol = POL_DEG;
            const float e_px = POL_EX, e_py = POL_EY, e_pz = POL_EZ;
#else
            const float p_pol = fabsf(2.0f * pol_perp_rate - 1.0f);
            const float e_px = 0.0f;
            const float e_py = (pol_perp_rate >= 0.5f) ? 1.0f : 0.0f;
            const float e_pz = (pol_perp_rate >= 0.5f) ? 0.0f : 1.0f;
#endif

            int ix = blockIdx.x * blockDim.x + threadIdx.x;
            int iy = blockIdx.y * blockDim.y + threadIdx.y;
            const bool valid_pixel = (ix < Ny && iy < Nz);
            const int pidx = valid_pixel ? (iy * Ny + ix) : 0;

            // Per-pixel state (initialised only for valid threads)
            float tx = 0.f, ty = 0.f, tz = 0.f;
            float R0 = 0.f, invR0 = 0.f;
            float ux = 0.f, uy = 0.f, uz = 0.f;
            float k_global = 0.f;
            float sb = 0.f, cb = 1.f;
            float Q_cut = 0.f;
            float cx = 0.f, cy = 0.f, cz = 0.f;
            float cos_accept = 0.f;
            float2 sum_rel = make_float2(0.0f, 0.0f);

            // Grid-uniform: with M=1 and g=0 the lattice-phase factor is
            // exactly (sn=0, cs=1), so sincos_2pi_dot_g_r collapses to the
            // stored amplitude.  g_vecs_in is a runtime pointer, so nvcc
            // cannot fold this itself.  With LATTICE_PRE the amplitudes
            // carry the factor already and it is skipped the same way.
            bool g_all_zero = true;
#if !LATTICE_PRE
            #pragma unroll
            for (int m = 0; m < M_BEAMS_COMPILE; ++m) {
                g_all_zero = g_all_zero
                    && (g_vecs_in[m*3+0] == 0.0f)
                    && (g_vecs_in[m*3+1] == 0.0f)
                    && (g_vecs_in[m*3+2] == 0.0f);
            }
#endif

            if (valid_pixel) {
                tx = x_coords[pidx];
                ty = y_coords[pidx];
                tz = z_coords[pidx];

                // Pixel sightline and unit vector from origin
                R0 = sqrtf(tx*tx + ty*ty + tz*tz);
                if (R0 > 0.0f) {
                    invR0 = 1.0f / R0;
                    ux = tx * invR0;
                    uy = ty * invR0;
                    uz = tz * invR0;
                }

                k_global = fabsf(kx_atom[0]);

                // Base phasor exp(i k R0).  The prologue and the per-atom
                // remainders are relative to the exact |t|; an fp32 R0 here
                // offsets the absolute pixel phase by about k ulp(R0).
#if PIX_PHASOR
                { const float2 e = pix_phasor[pidx]; cb = e.x; sb = e.y; }
#else
                sincos_k_times_reduced(k_global, R0, sb, cb);
#endif

                // Q_cut from local pixel size.  The Q between the pixel's and a
                // neighbour's direction is k |u - u_n| (= 2k sin(angle/2)).  The
                // form k sqrt(2 (1 - cos)) is the same quantity but loses it to
                // cancellation in FP32: below about 2.4e-4 rad between pixels,
                // 1 - cos rounds to zero and the cone was empty (found 8 Dec).
                {
                    int n_right = (ix + 1 < Ny) ? (pidx + 1) : ((ix > 0) ? (pidx - 1) : pidx);
                    int n_up    = (iy + 1 < Nz) ? (pidx + Ny) : ((iy > 0) ? (pidx - Ny) : pidx);

                    // neighbor +x/-x
                    float rx = x_coords[n_right];
                    float ry = y_coords[n_right];
                    float rz = z_coords[n_right];
                    float Rr = sqrtf(rx*rx + ry*ry + rz*rz);
                    float urx = 0.0f, ury = 0.0f, urz = 0.0f;
                    if (Rr > 0.0f) { float invRr = 1.0f / Rr; urx = rx*invRr; ury = ry*invRr; urz = rz*invRr; }
                    float dxr = ux - urx, dyr = uy - ury, dzr = uz - urz;
                    float Qx = k_global * __fsqrt_rn(dxr*dxr + dyr*dyr + dzr*dzr);

                    // neighbor +y/-y
                    float ux2 = x_coords[n_up];
                    float uy2 = y_coords[n_up];
                    float uz2 = z_coords[n_up];
                    float Ru = sqrtf(ux2*ux2 + uy2*uy2 + uz2*uz2);
                    float vux = 0.0f, vuy = 0.0f, vuz = 0.0f;
                    if (Ru > 0.0f) { float invRu = 1.0f / Ru; vux = ux2*invRu; vuy = uy2*invRu; vuz = uz2*invRu; }
                    float dxu = ux - vux, dyu = uy - vuy, dzu = uz - vuz;
                    float Qy = k_global * __fsqrt_rn(dxu*dxu + dyu*dyu + dzu*dzu);

                    // diagonal half-width in Q (approximate pixel "radius" in Q-space)
                    float Qhx = 0.5f * Qx;
                    float Qhy = 0.5f * Qy;
                    Q_cut = __fsqrt_rn(Qhx*Qhx + Qhy*Qhy);
                }

                // Normalized analyser centre axis
                float cen_norm = sqrtf(centre_x*centre_x + centre_y*centre_y + centre_z*centre_z);
                if (cen_norm > 0.0f) { float invC = 1.0f / cen_norm; cx = centre_x*invC; cy = centre_y*invC; cz = centre_z*invC; }
                cos_accept = cosf(accept_angle_rad);
            }

#if OUT_WAVE
            float ow_nx[OW_NF], ow_ny[OW_NF], ow_nz[OW_NF], ow_sg[OW_NF], ow_bd[OW_NF], ow_ig[OW_NF];
            float ow_kr[OW_NF], ow_ki[OW_NF], ow_tr[OW_NF], ow_ti[OW_NF];
            #pragma unroll
            for (int f = 0; f < OW_NF; ++f) {
                ow_nx[f] = 0.0f; ow_ny[f] = 0.0f; ow_nz[f] = 0.0f;
                ow_sg[f] = 0.0f; ow_bd[f] = 0.0f; ow_ig[f] = 0.0f;
                ow_kr[f] = 0.0f; ow_ki[f] = 0.0f; ow_tr[f] = 1.0f; ow_ti[f] = 0.0f;
            }
            if (valid_pixel) {
                #pragma unroll
                for (int f = 0; f < OW_NF; ++f) {
                    if (f < ow_nf) {
                        ow_nx[f] = ow_face[f*3 + 0];
                        ow_ny[f] = ow_face[f*3 + 1];
                        ow_nz[f] = ow_face[f*3 + 2];
                        const float* pf = &ow_pixf[(pidx * 3 + f) * 7];
                        ow_sg[f] = pf[0]; ow_bd[f] = pf[1]; ow_ig[f] = pf[2];
                        ow_kr[f] = pf[3]; ow_ki[f] = pf[4]; ow_tr[f] = pf[5]; ow_ti[f] = pf[6];
                    }
                }
            }
#if OW_KOSSEL
            float b_on = 0.0f, b_gx = 0.0f, b_gy = 0.0f, b_gz = 0.0f;
            float b_l1r = 0.0f, b_l1i = 0.0f, b_l2r = 0.0f, b_l2i = 0.0f;
            float b_z1 = 0.0f, b_z2 = 0.0f;
            float b_a1r = 0.0f, b_a1i = 0.0f, b_a2r = 0.0f, b_a2i = 0.0f;
            float b_b1r = 0.0f, b_b1i = 0.0f, b_b2r = 0.0f, b_b2i = 0.0f;
            if (valid_pixel) {
                const float* pb = &ow_pixb[pidx * 18];
                b_on = pb[0];
                if (b_on != 0.0f) {
                    b_gx = pb[1];  b_gy = pb[2];  b_gz = pb[3];
                    b_l1r = pb[4]; b_l1i = pb[5]; b_l2r = pb[6]; b_l2i = pb[7];
                    b_z1 = pb[8];  b_z2 = pb[9];
                    b_a1r = pb[10]; b_a1i = pb[11]; b_a2r = pb[12]; b_a2i = pb[13];
                    b_b1r = pb[14]; b_b1i = pb[15]; b_b2r = pb[16]; b_b2i = pb[17];
                }
            }
#endif
#endif

            // Shared memory: every thread, valid pixel or not, takes part in
            // the loads and reaches every __syncthreads below.
            __shared__ float  s_px[CHUNK_SIZE];
            __shared__ float  s_py[CHUNK_SIZE];
            __shared__ float  s_pz[CHUNK_SIZE];
            __shared__ float2 s_amp_M[CHUNK_SIZE * M_BEAMS_COMPILE];
            __shared__ float2 s_anm[CHUNK_SIZE];
            __shared__ float  s_params[CHUNK_SIZE * 11];
            __shared__ float  s_f0z[CHUNK_SIZE];

            const int threads_in_block = blockDim.x * blockDim.y;
            const int t_id = threadIdx.y * blockDim.x + threadIdx.x;

            for (int base = 0; base < nAtoms; base += CHUNK_SIZE) {
                for (int t = t_id; t < CHUNK_SIZE; t += threads_in_block) {
                    int a = base + t;
                    if (a < nAtoms) {
                        s_px[t] = px[a]; s_py[t] = py[a]; s_pz[t] = pz[a];
                        #pragma unroll
                        for (int m = 0; m < M_BEAMS_COMPILE; ++m) {
                            s_amp_M[t * M_BEAMS_COMPILE + m] =
                                initial_amp[a * M_BEAMS_COMPILE + m];
                        }
                        s_anm[t]= scattering_anom[a];
                        s_f0z[t]= f0_zero[a];
                        #pragma unroll
                        for (int j=0;j<11;++j)
                            s_params[t*11 + j] = f0_params[a*11 + j];
                    }
                }
                __syncthreads();

                // ---- per-(chunk, pixel) local origin ------------------------
                // Atom positions arrive as offsets d = r_a - r0 for this chunk.
                // Everything of magnitude |r0| is resolved here, once per chunk
                // per pixel, in double-float, so the atom loop only rounds
                // quantities of magnitude |d| and the FP32 phase floor becomes
                // k*|d|*eps instead of k*|r_a|*eps.
                const int cidx = base / CHUNK_SIZE;
                float s0 = 0.0f, c0 = 1.0f;
                float R0p = R0, invR0p = invR0;
                float upx = ux, upy = uy, upz = uz;
                float qx = tx, qy = ty, qz = tz;

                // Lattice-phase factor of the chunk origin per channel.  Atom
                // positions in the loop are offsets from r0, so channel m's
                // exp(2 pi i g_m . r_a) = exp(2 pi i g_m . r0) exp(2 pi i g_m . d):
                // without the origin factor each 128-atom chunk gets its own
                // arbitrary phase and the m > 0 channel sums incoherently.
                float sg_org[M_BEAMS_COMPILE], cg_org[M_BEAMS_COMPILE];
                #pragma unroll
                for (int m = 0; m < M_BEAMS_COMPILE; ++m) { sg_org[m] = 0.0f; cg_org[m] = 1.0f; }

                if (apply_origin && valid_pixel) {
                    float ox = chunk_org[cidx*3 + 0];
                    float oy = chunk_org[cidx*3 + 1];
                    float oz = chunk_org[cidx*3 + 2];
                    if (!g_all_zero) {
                        #pragma unroll
                        for (int m = 0; m < M_BEAMS_COMPILE; ++m) {
                            sincos_2pi_dot_g_r(g_vecs_in[m*3+0], g_vecs_in[m*3+1], g_vecs_in[m*3+2],
                                               ox, oy, oz, sg_org[m], cg_org[m]);
                        }
                    }

                    // R0 = |t| as a double-float
                    float tt_h, tt_l; df_dot3(tx,ty,tz, tx,ty,tz, tt_h, tt_l);
                    float R0h    = sqrtf(tt_h);
                    float invR0h = 1.0f / R0h;
                    float R0l    = (fmaf(-R0h, R0h, tt_h) + tt_l) * (0.5f * invR0h);

                    float td_h, td_l; df_dot3(tx,ty,tz, ox,oy,oz, td_h, td_l);
                    float oo_h, oo_l; df_dot3(ox,oy,oz, ox,oy,oz, oo_h, oo_l);

                    // s = (t . r0)/R0 as a double-float.  This split sets the
                    // floor: with sp0h alone the fp32 rounding of an |r0|-sized
                    // quantity dominates however many series terms are summed.
                    float sp0h = td_h * invR0h;
                    float sp0l = (fmaf(-sp0h, R0h, td_h)
                                  + (td_l - sp0h * R0l)) * invR0h;

                    float dR_h, dR_l;
#if PROLOGUE_MODE == 2
                    // Binomial series: dR = R0*(sqrt(1+t)-1) with
                    //   t = -2 s/R0 + |r0|^2/R0^2; the k=1 term is -s + |r0|^2/(2 R0).
                    // Limitation: |r0|^2/(2 R0) is formed in plain fp32, so
                    // this floors at k*|r0|^2*eps/(2 R0) regardless of N_PRO.
                    // Fine for sub-micron samples, not general.
                    float tv = fmaf(oo_h, invR0h * invR0h, -2.0f * sp0h * invR0h);
                    float coeff = 0.5f, tk = tv, Qs = 0.0f;
                    #pragma unroll
                    for (int kk = 2; kk <= N_PRO; ++kk) {
                        float kf = (float)kk;
                        coeff = coeff * ((0.5f - (kf - 1.0f)) / kf);
                        tk = tk * tv;
                        Qs = fmaf(coeff, tk, Qs);
                    }
                    dR_h = -sp0h;
                    dR_l = -sp0l + fmaf(oo_h, 0.5f * invR0h, R0h * Qs);
#else
                    // Exact algebraic form (default):
                    //   dR = (|r0|^2 - 2 t.r0) / (|t - r0| + |t|)
                    // No series, no truncation.  The numerator cancels when
                    // dR ~ 0, but it is carried as a double-float so dR stays
                    // good to |r0| * eps^2.
                    float s_, e_;
                    two_sum(tt_h, -2.0f * td_h, s_, e_);
                    float a_h = s_, a_l = e_ + (tt_l - 2.0f * td_l);
                    two_sum(a_h, oo_h, s_, e_);
                    float w2h = s_, w2l = (e_ + a_l) + oo_l;

                    float Rph   = sqrtf(w2h);
                    float invRph = 1.0f / Rph;
                    float Rpl   = (fmaf(-Rph, Rph, w2h) + w2l) * (0.5f * invRph);

                    two_sum(oo_h, -2.0f * td_h, s_, e_);
                    float num_h = s_, num_l = e_ + (oo_l - 2.0f * td_l);
                    two_sum(Rph, R0h, s_, e_);
                    float den_h = s_, den_l = (e_ + Rpl) + R0l;
                    float invden = 1.0f / den_h;
                    dR_h = num_h * invden;
                    dR_l = (fmaf(-dR_h, den_h, num_h)
                            + (num_l - dR_h * den_l)) * invden;
#endif

                    // Chunk phasor exp(i k (r0x + dR)).  The two_sum
                    // renormalises the pair before the reduction; required.
                    float ph_h, ph_e; two_sum(ox, dR_h, ph_h, ph_e);
                    sincos_k_times_reduced_dd(k_global, ph_h, ph_e + dR_l, s0, c0);

                    // Rebase the pixel geometry on the shifted origin.  fp32 is
                    // sufficient from here because |d| is small.
                    R0p    = R0h + (dR_h + dR_l);
                    invR0p = 1.0f / R0p;
                    qx = tx - ox; qy = ty - oy; qz = tz - oz;
                    upx = qx * invR0p; upy = qy * invR0p; upz = qz * invR0p;
                }

#if OUT_WAVE
                // Exit depth and factor D = t exp(i kappa d) of the chunk
                // origin per face pair; atoms then add exp(i kappa delta) for
                // their offset delta (small argument when origins are on).
                float ow_do[OW_NF], ow_Dr[OW_NF], ow_Di[OW_NF];
#if OW_KOSSEL
                float bsg_o = 0.0f, bcg_o = 1.0f;
                float b_e1r = 1.0f, b_e1i = 0.0f, b_e2r = 1.0f, b_e2i = 0.0f;
#endif
                {
                    float ox_ = 0.0f, oy_ = 0.0f, oz_ = 0.0f;
                    if (apply_origin && valid_pixel) {
                        ox_ = chunk_org[cidx*3 + 0];
                        oy_ = chunk_org[cidx*3 + 1];
                        oz_ = chunk_org[cidx*3 + 2];
                    }
                    #pragma unroll
                    for (int f = 0; f < OW_NF; ++f) {
                        const float so = fmaf(ow_nz[f], oz_, fmaf(ow_ny[f], oy_, ow_nx[f] * ox_));
                        ow_do[f] = ow_sg[f] * (ow_bd[f] - so);
                        float sn = 0.0f, cs = 1.0f, mg = 1.0f;
                        if (apply_origin && valid_pixel && ow_sg[f] != 0.0f) {
                            sincos_k_times_reduced(ow_kr[f], ow_do[f], sn, cs);
                            mg = __expf(-ow_ki[f] * ow_do[f]);
                        }
                        const float er = mg * cs, ei = mg * sn;
                        ow_Dr[f] = ow_tr[f] * er - ow_ti[f] * ei;
                        ow_Di[f] = ow_tr[f] * ei + ow_ti[f] * er;
                    }
#if OW_KOSSEL
                    if (valid_pixel && b_on != 0.0f) {
                        sincos_2pi_dot_g_r(b_gx, b_gy, b_gz, ox_, oy_, oz_, bsg_o, bcg_o);
                        if (apply_origin) {
                            const float u1 = ow_do[0] - b_z1, u2 = ow_do[0] - b_z2;
                            float s1, c1, s2, c2;
                            sincos_k_times_reduced(b_l1i, u1, s1, c1);
                            sincos_k_times_reduced(b_l2i, u2, s2, c2);
                            const float m1 = __expf(b_l1r * u1), m2 = __expf(b_l2r * u2);
                            b_e1r = m1 * c1; b_e1i = m1 * s1;
                            b_e2r = m2 * c2; b_e2i = m2 * s2;
                        }
                    }
#endif
                }
#endif

                float2 csum = make_float2(0.0f, 0.0f);

#if STAGE_C
                // ---- Stage C: per-(chunk, pixel) scattering prefactor -------
                // f0(Q), anomalous terms, polarization, forward removal and
                // r_e are constant over a chunk to within 2.4 * |d| / R0, so
                // they are applied once when the chunk sum is folded in.  The
                // error scales with the chunk radius (~1 nm), not the sample.
                // Requires a single species per launch: parameters are read
                // at atom index 0.
                float2 stot_c = make_float2(1.0f, 0.0f);
                if (valid_pixel) {
                    float dotv_c = upx;                       // +x incidence
                    float tmp_c  = 2.0f * (1.0f - dotv_c);
                    if (tmp_c < 0.0f) tmp_c = 0.0f;
                    float Q_c = (tmp_c > 0.0f)
                              ? (k_global * (tmp_c * rsqrtf(tmp_c))) : 0.0f;
                    float f0c = get_f0_from_params(Q_c, f0_params);
                    stot_c.x = f0c + scattering_anom[0].x;
                    stot_c.y = scattering_anom[0].y;
#if FWD_WINDOW
                    if (remove_forward) {
                        // window at the chunk origin's direction: W~ varies by
                        // k |d| / R0 across the chunk, far below its 1/h scale
                        const float w_c = fwd_window_w(k_global * upy, k_global * upz);
                        stot_c.x -= w_c * (f0_zero[0] + scattering_anom[0].x);
                        stot_c.y -= w_c * scattering_anom[0].y;
                    }
#else
                    // Cone test on Q^2 from the transverse components of the
                    // chunk-origin direction (see the per-pair path).
                    if (remove_forward) {
                        const float omc = 1.0f - upx;
                        const float qc2 = k_global * k_global * fmaf(omc, omc, fmaf(upy, upy, upz * upz));
                        if (qc2 < Q_cut * Q_cut) {
                            stot_c.x -= (f0_zero[0] + scattering_anom[0].x);
                            stot_c.y -= scattering_anom[0].y;
                        }
                    }
#endif
                    if (apply_polarization) {
                        // P = (1-p)(1+cos^2 2th)/2 + p(1-(e.r)^2), at the chunk
                        // origin.  1-(e.r)^2 is formed as |e x r|^2: the
                        // difference cancels to nothing in fp32 when the
                        // polarization is nearly extinguished (e.r -> 1).
                        float cx_ = e_py * upz - e_pz * upy;
                        float cy_ = e_pz * upx - e_px * upz;
                        float cz_ = e_px * upy - e_py * upx;
                        float s2_ = fmaf(cz_, cz_, fmaf(cy_, cy_, cx_ * cx_));
                        float P = fmaf(0.5f * (1.0f - p_pol), 1.0f + dotv_c * dotv_c,
                                       p_pol * s2_);
                        P = fminf(1.0f, fmaxf(0.0f, P));
                        float sc = (P > 0.0f) ? (P * rsqrtf(P)) : 0.0f;
                        stot_c.x *= sc; stot_c.y *= sc;
                    }
                    stot_c.x *= rE_F; stot_c.y *= rE_F;
                }
#endif

                // Only valid pixels process atoms
                if (valid_pixel) {
                    #pragma unroll UNROLL_ATOMS
                    for (int j = 0; j < CHUNK_SIZE; ++j) {
                        int a = base + j;
                        if (a >= nAtoms) break;

                        float ax = s_px[j];
                        float ay = s_py[j];
                        float az = s_pz[j];

#if STAGE_C
                        {   // geometry and phase only; amplitude terms are in
                            // stot_c.  R0p/r_det = 1/(1+poly) ~ 1 - poly, so
                            // the spherical decay is one add.
                            float sproj = fmaf(upz, az, fmaf(upy, ay, upx*ax));
                            float a2    = fmaf(az, az, fmaf(ay, ay, ax*ax));
                            float tval  = fmaf(a2, invR0p * invR0p,
                                               -2.0f * sproj * invR0p);
                            float poly  = sqrt1pm1_series(tval);
                            float s_rel, c_rel;
                            sincos_k_times_reduced(k_global,
                                                   fmaf(R0p, poly, ax),
                                                   s_rel, c_rel);
                            float w  = apply_spherical_decay ? (1.0f - poly) : 1.0f;
                            float wr = w * c_rel, wi = w * s_rel;
                            float2 Eg = s_amp_M[j * M_BEAMS_COMPILE + 0];
                            csum.x += Eg.x * wr - Eg.y * wi;
                            csum.y += Eg.x * wi + Eg.y * wr;
                            continue;
                        }
#endif

                        float dx = qx - ax;
                        float dy = qy - ay;
                        float dz = qz - az;
                        float d2 = dx*dx + dy*dy + dz*dz;
                        if (!(d2 > 0.0f)) continue;

                        #if GLOBAL_USE_SERIES
                        // r_det never enters the phase in the series path, so
                        // the 2-ulp rsqrtf is ample for dotv, Q and the 1/r decay.
                        float inv_r = rsqrtf(d2);
                        float r_det = d2 * inv_r;
                        #else
                        float r_det = sqrtf(d2);
                        float inv_r = 1.0f / r_det;
                        #endif

                        // +x incidence approximation
                        float dotv = dx * inv_r;

                        float tmp = 2.0f * (1.0f - dotv);
                        if (tmp < 0.0f) tmp = 0.0f;
                        float Q_val = (tmp > 0.0f)
                                    ? (k_global * (tmp * rsqrtf(tmp)))
                                    : 0.0f;

                        const float* param_ptr = &s_params[j*11];
                        float real_part, imag_part;
#if OUT_WAVE
                        {
                            const float rhx = dx * inv_r;
                            const float rhy = dy * inv_r;
                            const float rhz = dz * inv_r;
                            float cgm[M_BEAMS_COMPILE], sgm[M_BEAMS_COMPILE];
                            #pragma unroll
                            for (int m = 0; m < M_BEAMS_COMPILE; ++m) {
                                float sg = 0.0f, cg = 1.0f;
                                if (!g_all_zero) {
                                    float sl, cl;
                                    sincos_2pi_dot_g_r(g_vecs_in[m*3+0], g_vecs_in[m*3+1], g_vecs_in[m*3+2],
                                                       ax, ay, az, sl, cl);
                                    cg = cl * cg_org[m] - sl * sg_org[m];
                                    sg = sl * cg_org[m] + cl * sg_org[m];
                                }
                                cgm[m] = cg; sgm[m] = sg;
                            }
                            const float2* amp_j = &s_amp_M[j * M_BEAMS_COMPILE];
                            const float2 S0 = ow_chan_sum(rhx, rhy, rhz, 0.0f, 0.0f, 0.0f,
                                                          k_global, g_vecs_in, param_ptr,
                                                          s_anm[j], s_f0z[j], amp_j, cgm, sgm,
                                                          remove_forward, Q_cut, ow_qfw2,
                                                          apply_polarization, p_pol, e_px, e_py, e_pz);

                            // Exit face: shortest path along the pixel
                            // direction; dl = depth offset from the chunk origin.
                            int fs = -1;
                            float ds = 0.0f, dl = 0.0f, Lbest = 3.0e38f;
                            float bkr = 0.0f, bki = 0.0f, bDr = 1.0f, bDi = 0.0f;
                            float btr = 1.0f, bti = 0.0f;
                            #pragma unroll
                            for (int f = 0; f < OW_NF; ++f) {
                                if (ow_sg[f] != 0.0f) {
                                    const float df = -ow_sg[f] * fmaf(ow_nz[f], az,
                                                     fmaf(ow_ny[f], ay, ow_nx[f] * ax));
                                    const float dep = ow_do[f] + df;
                                    const float L = fmaxf(dep, 0.0f) * ow_ig[f];
                                    if (L < Lbest) {
                                        Lbest = L; fs = f; ds = dep; dl = df;
                                        bkr = ow_kr[f]; bki = ow_ki[f];
                                        bDr = ow_Dr[f]; bDi = ow_Di[f];
                                        btr = ow_tr[f]; bti = ow_ti[f];
                                    }
                                }
                            }

                            if (fs < 0 && ow_nf > 0) {
                                // runs parallel to every face pair: never leaves
                                real_part = 0.0f; imag_part = 0.0f;
                            }
#if OW_KOSSEL
                            else if (b_on != 0.0f && fs == 0) {
                                // Two-beam outgoing wave: A_0 on the direct
                                // branch, A_g on the branch through g'.
                                float e1r, e1i, e2r, e2i;
                                // origin factor times a small-argument
                                // correction; a block spanning a Morton jump
                                // takes the absolute depth instead
                                if (apply_origin && fabsf(b_l1i * dl) < 3.0f && fabsf(b_l2i * dl) < 3.0f
                                    && fabsf(b_l1r * dl) < 20.0f && fabsf(b_l2r * dl) < 20.0f) {
                                    float s1, c1, s2, c2;
                                    __sincosf(b_l1i * dl, &s1, &c1);
                                    __sincosf(b_l2i * dl, &s2, &c2);
                                    const float m1 = __expf(b_l1r * dl), m2 = __expf(b_l2r * dl);
                                    const float x1r = m1 * c1, x1i = m1 * s1;
                                    const float x2r = m2 * c2, x2i = m2 * s2;
                                    e1r = b_e1r * x1r - b_e1i * x1i; e1i = b_e1r * x1i + b_e1i * x1r;
                                    e2r = b_e2r * x2r - b_e2i * x2i; e2i = b_e2r * x2i + b_e2i * x2r;
                                } else {
                                    const float u1 = ds - b_z1, u2 = ds - b_z2;
                                    float s1, c1, s2, c2;
                                    sincos_k_times_reduced(b_l1i, u1, s1, c1);
                                    sincos_k_times_reduced(b_l2i, u2, s2, c2);
                                    const float m1 = __expf(b_l1r * u1), m2 = __expf(b_l2r * u2);
                                    e1r = m1 * c1; e1i = m1 * s1;
                                    e2r = m2 * c2; e2i = m2 * s2;
                                }
                                const float A0r = b_a1r*e1r - b_a1i*e1i + b_a2r*e2r - b_a2i*e2i;
                                const float A0i = b_a1r*e1i + b_a1i*e1r + b_a2r*e2i + b_a2i*e2r;
                                const float Agr = b_b1r*e1r - b_b1i*e1i + b_b2r*e2r - b_b2i*e2i;
                                const float Agi = b_b1r*e1i + b_b1i*e1r + b_b2r*e2i + b_b2i*e2r;
                                float sl, cl;
                                sincos_2pi_dot_g_r(b_gx, b_gy, b_gz, ax, ay, az, sl, cl);
                                const float cgp = cl * bcg_o - sl * bsg_o;
                                const float sgp = sl * bcg_o + cl * bsg_o;
                                const float tgr = Agr * cgp - Agi * sgp;
                                const float tgi = Agr * sgp + Agi * cgp;
                                const float2 S1 = ow_chan_sum(rhx, rhy, rhz,
                                                              TWOPI_H * b_gx, TWOPI_H * b_gy, TWOPI_H * b_gz,
                                                              k_global, g_vecs_in, param_ptr,
                                                              s_anm[j], s_f0z[j], amp_j, cgm, sgm,
                                                              remove_forward, Q_cut, ow_qfw2,
                                                              apply_polarization, p_pol, e_px, e_py, e_pz);
                                real_part = S0.x * A0r - S0.y * A0i + S1.x * tgr - S1.y * tgi;
                                imag_part = S0.x * A0i + S0.y * A0r + S1.x * tgi + S1.y * tgr;
                            }
#endif
                            else {
                                float Dr = 1.0f, Di = 0.0f;
                                if (fs >= 0) {
                                    float sn, cs, mg;
                                    if (apply_origin && fabsf(bkr * dl) < 3.0f && fabsf(bki * dl) < 20.0f) {
                                        __sincosf(bkr * dl, &sn, &cs);
                                        mg = __expf(-bki * dl);
                                        const float er = mg * cs, ei = mg * sn;
                                        Dr = bDr * er - bDi * ei;
                                        Di = bDr * ei + bDi * er;
                                    } else {
                                        sincos_k_times_reduced(bkr, ds, sn, cs);
                                        mg = __expf(-bki * ds);
                                        const float er = mg * cs, ei = mg * sn;
                                        Dr = btr * er - bti * ei;
                                        Di = btr * ei + bti * er;
                                    }
                                }
                                real_part = S0.x * Dr - S0.y * Di;
                                imag_part = S0.x * Di + S0.y * Dr;
                            }
                        }
#elif M_BEAMS_COMPILE == 1
                        float f0v = get_f0_from_params(Q_val, param_ptr);

                        // Scattering factor, optionally minus the forward amplitude
                        float2 s_tot;
                        s_tot.x = f0v + s_anm[j].x;
                        s_tot.y = s_anm[j].y;

#if FWD_WINDOW
                        if (remove_forward) {
                            const float w_p = fwd_window_w(k_global * dy * inv_r, k_global * dz * inv_r);
                            s_tot.x -= w_p * (s_f0z[j] + s_anm[j].x);
                            s_tot.y -= w_p * s_anm[j].y;
                        }
#else
                        // Cone test on Q^2 = k^2 (sin^2 + (1 - cos)^2) from the
                        // transverse components: Q_val's 2 (1 - dotv) rounds to
                        // zero in FP32 below about 2.4e-4 rad, which would put
                        // every near-forward pair inside the cone.  Q_val itself
                        // (for f0) is unchanged.
                        if (remove_forward) {
                            const float omc = 1.0f - dotv;
                            const float qc2 = k_global * k_global
                                            * fmaf(omc, omc, (dy * dy + dz * dz) * inv_r * inv_r);
                            if (qc2 < Q_cut * Q_cut) {
                                s_tot.x -= (s_f0z[j] + s_anm[j].x);
                                s_tot.y -= (s_anm[j].y);
                            }
                        }
#endif

                        float2 amp = s_amp_M[j];
                        real_part = amp.x * s_tot.x - amp.y * s_tot.y;
                        imag_part = amp.x * s_tot.y + amp.y * s_tot.x;
#else
                        // M-channel coherent sum (Eq. 13).  Channel m is the
                        // envelope riding on carrier k_m = k_in + 2 pi g_m, so
                        // its momentum transfer to this pixel is
                        // Q_m = |k r_hat - k_m|, not the forward-channel Q.
                        // f0, the polarization factor and the forward-removal
                        // test are therefore evaluated per channel; forward
                        // removal applies only to channel 0 (the only channel
                        // with an incident wave to cancel against).  At a
                        // Bragg pixel the m>0 channel has Q_m ~ 0 and carries
                        // the refraction/absorption of the diffracted wave.
                        real_part = 0.0f; imag_part = 0.0f;
                        {
                            const float rhx = dx * inv_r;
                            const float rhy = dy * inv_r;
                            const float rhz = dz * inv_r;
                            #pragma unroll
                            for (int m = 0; m < M_BEAMS_COMPILE; ++m) {
                                const float gx = g_vecs_in[m*3 + 0];
                                const float gy = g_vecs_in[m*3 + 1];
                                const float gz = g_vecs_in[m*3 + 2];
                                // 2 pi g_m in rad/m
                                const float Gx = TWOPI_H * gx;
                                const float Gy = TWOPI_H * gy;
                                const float Gz = TWOPI_H * gz;
                                // k_m = k x_hat + G_m
                                const float kmx = k_global + Gx;
                                const float kmy = Gy;
                                const float kmz = Gz;
                                // Q_m^2 = |k r_hat - k_m|^2
                                const float qmx = k_global * rhx - kmx;
                                const float qmy = k_global * rhy - kmy;
                                const float qmz = k_global * rhz - kmz;
                                float Qm2 = fmaf(qmz, qmz, fmaf(qmy, qmy, qmx * qmx));
                                if (Qm2 < 0.0f) Qm2 = 0.0f;
                                const float Q_m = sqrtf(Qm2);

                                float2 s_m;
                                s_m.x = get_f0_from_params(Q_m, param_ptr) + s_anm[j].x;
                                s_m.y = s_anm[j].y;
                                if (m == 0 && remove_forward && (Q_m < Q_cut)) {
                                    s_m.x -= (s_f0z[j] + s_anm[j].x);
                                    s_m.y -= (s_anm[j].y);
                                }
                                if (apply_polarization) {
                                    // Unpolarized term uses the angle between
                                    // this channel's carrier and the pixel
                                    // direction; the p-term is the sigma
                                    // component and is channel independent.
                                    const float kmn = sqrtf(fmaf(kmz, kmz, fmaf(kmy, kmy, kmx * kmx)));
                                    const float inv_kmn = (kmn > 0.0f) ? (1.0f / kmn) : 0.0f;
                                    const float cm = (kmx * rhx + kmy * rhy + kmz * rhz) * inv_kmn;
                                    const float cx_ = e_py * rhz - e_pz * rhy;
                                    const float cy_ = e_pz * rhx - e_px * rhz;
                                    const float cz_ = e_px * rhy - e_py * rhx;
                                    const float s2_ = fmaf(cz_, cz_, fmaf(cy_, cy_, cx_ * cx_));
                                    float P = fmaf(0.5f * (1.0f - p_pol), 1.0f + cm * cm,
                                                   p_pol * s2_);
                                    P = fminf(1.0f, fmaxf(0.0f, P));
                                    const float sc = (P > 0.0f) ? (P * rsqrtf(P)) : 0.0f;
                                    s_m.x *= sc; s_m.y *= sc;
                                }

                                float sg = 0.0f, cg = 1.0f;
                                if (!g_all_zero) {
                                    float sl, cl;
                                    sincos_2pi_dot_g_r(gx, gy, gz, ax, ay, az, sl, cl);
                                    // compose with the chunk-origin phasor
                                    cg = cl * cg_org[m] - sl * sg_org[m];
                                    sg = sl * cg_org[m] + cl * sg_org[m];
                                }
                                const float2 Eg = s_amp_M[j * M_BEAMS_COMPILE + m];
                                // Eg * exp(+2 pi i g_m . r_a)
                                const float er = Eg.x * cg - Eg.y * sg;
                                const float ei = Eg.x * sg + Eg.y * cg;
                                real_part += er * s_m.x - ei * s_m.y;
                                imag_part += er * s_m.y + ei * s_m.x;
                            }
                        }
#endif

                        float delta_r;
                        #if GLOBAL_USE_SERIES
                            if (R0p > 0.0f) {
                                float sproj = fmaf(upz, az, fmaf(upy, ay, upx*ax));
                                float a2    = fmaf(az, az, fmaf(ay, ay, ax*ax));
                                float tval  = -2.0f * sproj * invR0p + a2 * (invR0p * invR0p);
                                delta_r = R0p * sqrt1pm1_series(tval);
                            } else {
                                delta_r = r_det;
                            }
                        #else
                            // Exact: |q - a| - |q| = (|a|^2 - 2 q.a) / (|q - a| + |q|),
                            // q the pixel from the chunk origin (the chunk
                            // phasor holds k (r0x + R0p - R0)).  The plain
                            // difference r_det - R0p of two |q|-sized fp32
                            // values is off by ~k |q| eps, random beyond ~1 mm.
                            {
                                const float qa = fmaf(qz, az, fmaf(qy, ay, qx * ax));
                                const float aa = fmaf(az, az, fmaf(ay, ay, ax * ax));
                                delta_r = fmaf(-2.0f, qa, aa) / (r_det + R0p);
                            }
                        #endif

                        float s_rel, c_rel;
                        sincos_k_times_reduced(k_global, ax + delta_r, s_rel, c_rel);

                        float2 val;
                        val.x = real_part * c_rel - imag_part * s_rel;
                        val.y = real_part * s_rel + imag_part * c_rel;

#if M_BEAMS_COMPILE == 1 && !OUT_WAVE
                        if (apply_polarization) {
                            // P = (1-p)(1+cos^2 2th)/2 + p(1-(e.r)^2), r the
                            // unit vector from this atom to the pixel.
                            // 1-(e.r)^2 = |e x r|^2 / r^2, which keeps full
                            // relative precision when e.r is close to 1.
                            float cx_ = e_py * dz - e_pz * dy;
                            float cy_ = e_pz * dx - e_px * dz;
                            float cz_ = e_px * dy - e_py * dx;
                            float s2_ = fmaf(cz_, cz_, fmaf(cy_, cy_, cx_ * cx_)) * (inv_r * inv_r);
                            float P = fmaf(0.5f * (1.0f - p_pol), 1.0f + dotv * dotv,
                                           p_pol * s2_);
                            P = fminf(1.0f, fmaxf(0.0f, P));
                            float sc = (P > 0.0f) ? (P * rsqrtf(P)) : 0.0f;
                            val.x *= sc; val.y *= sc;
                        }
#endif  // M_BEAMS_COMPILE == 1 && !OUT_WAVE (multi-beam folds P per channel above)

                        // Optional analyser
                        if (apply_analyser) {
                            // Unit direction atom -> pixel.  The acceptance
                            // test is a hard threshold in cosang, so a 2-ulp
                            // rsqrtf error flips atoms across the boundary;
                            // keep the correctly rounded reciprocal.
                            float inv_rd = 1.0f / sqrtf(d2);
                            float rux = dx * inv_rd;
                            float ruy = dy * inv_rd;
                            float ruz = dz * inv_rd;
                            float cosang = rux*cx + ruy*cy + ruz*cz;
                            cosang = fminf(1.0f, fmaxf(-1.0f, cosang));

                            float scaleA = 1.0f;
                            if (analyser_kind == 1) {
                                // top-hat acceptance
                                if (cosang < cos_accept) scaleA = 0.0f;
                            } else if (analyser_kind == 2) {
                                float delta = acosf(cosang);
                                float hw = darwin_halfwidth_rad;
                                if (hw > 0.0f) {
                                    float r = delta / hw;
                                    scaleA = 1.0f / (1.0f + r*r);
                                } else {
                                    scaleA = 1.0f;
                                }
                            }
                            val.x *= scaleA; val.y *= scaleA;
                        }

                        // Optional relative spherical decay
                        float amp_rel = 1.0f;
                        if (apply_spherical_decay) {
                            amp_rel = (R0p > 0.0f) ? (R0p * inv_r) : 1.0f;
                        }

                        csum.x += val.x * rE_F * amp_rel;
                        csum.y += val.y * rE_F * amp_rel;
                    }
                }
                if (valid_pixel) {
#if STAGE_C
                    float rr = csum.x * c0 - csum.y * s0;
                    float ii = csum.x * s0 + csum.y * c0;
                    sum_rel.x += rr * stot_c.x - ii * stot_c.y;
                    sum_rel.y += rr * stot_c.y + ii * stot_c.x;
#else
                    sum_rel.x += csum.x * c0 - csum.y * s0;
                    sum_rel.y += csum.x * s0 + csum.y * c0;
#endif
                }
                __syncthreads();
            }

            if (valid_pixel) {
                float2 sum_rot;
                sum_rot.x = sum_rel.x * cb - sum_rel.y * sb;
                sum_rot.y = sum_rel.x * sb + sum_rel.y * cb;

                detector_field[pidx].x += sum_rot.x;
                detector_field[pidx].y += sum_rot.y;
            }
        } // kernel

        } // extern "C"
        ''';

        kernel_module = hardware.raw_module(
            _cuda_source,
                f'-DN_SERIES={N}',
                f'-DGLOBAL_USE_SERIES={global_use_series}',
                f'-DM_BEAMS_COMPILE={M_compile}',
                f'-DCHUNK_SIZE={chunk_size}',
                f'-DUNROLL_ATOMS={unroll}',
                f'-DN_PRO={n_pro}',
                f'-DPROLOGUE_MODE={pro_mode}',
                f'-DSTAGE_C={stage_c}',
                f'-DOUT_WAVE={ow}',
                f'-DOW_NF={ow_nf_c}',
                f'-DOW_KOSSEL={ow_k_c}',
                f'-DLATTICE_PRE={lat_pre}',
                f'-DPIX_PHASOR={pix_phz}',
                f'-DPOL_EXPLICIT={pol_explicit}',
                f'-DPOL_DEG={pol_deg:.9e}f',
                f'-DPOL_EX={pol_ex:.9e}f',
                f'-DPOL_EY={pol_ey:.9e}f',
                f'-DPOL_EZ={pol_ez:.9e}f',
                f'-DFWD_WINDOW={fwd_win}',
                f'-DWIN_HY={w_hy:.9e}f',
                f'-DWIN_HZ={w_hz:.9e}f',
                f'-DWIN_SY={w_sy:.9e}f',
                f'-DWIN_SZ={w_sz:.9e}f',
                f'-DWIN_QW2={w_qw2:.9e}f',
            *((f'-maxrregcount={int(maxreg)}',) if maxreg else ())
        )
        kern = kernel_module.get_function('interaction_kernal')
        self._interaction_kernel_cache[key] = kern
        return kern
    
    @staticmethod
    def build_ein_sampler_kernel():
        """
        Build the kernel that bilinearly samples E0, tau and phi on the beam grid.

        For each position the kernel projects to beam-basis (u, v), samples
        tau, phi and E0 bilinearly, and forms
        Ein = E0 * exp(-f * tau) * exp(i * f * phi), with f the depth fraction
        along the beam direction.

        Returns:
            cupy.RawKernel: Kernel handle named "ein_bilinear_kernel".

        Notes:
            - Out-of-bounds samples are set to zero (no edge clamping).
            - Positions and grid spacings are in Angstrom.
        """
        if cp is None:
            raise RuntimeError("CuPy is required for build_ein_sampler_kernel")

        src = r'''
        #ifndef __CUDACC_RTC__
        #include <math.h>
        #endif

        extern "C" __global__
        void ein_bilinear_kernel(
            const float* __restrict__ pos,   // (N,3) in Angstrom
            const int N,

            const float* __restrict__ tau,   // (NyB*NzB)
            const float* __restrict__ phi,   // (NyB*NzB)
            const float2* __restrict__ E0,   // (NyB*NzB)

            const int NyB,
            const int NzB,

            const float inv_du,
            const float inv_dv,
            const float uc,
            const float vc,

            const float* __restrict__ e1,    // len=3
            const float* __restrict__ e2,    // len=3
            const float* __restrict__ khat,  // len=3

            const float s_min,
            const float s_max,

            float2* __restrict__ out_amp
        )
        {
            int tid = blockDim.x * blockIdx.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            float denom = s_max - s_min;
            if (!(denom > 0.0f)) denom = 1.0f;

            for (int i = tid; i < N; i += stride)
            {
                float x = pos[3*i + 0];
                float y = pos[3*i + 1];
                float z = pos[3*i + 2];

                // Project to beam basis
                float au = e1[0]*x + e1[1]*y + e1[2]*z;
                float av = e2[0]*x + e2[1]*y + e2[2]*z;

                // Continuous -> grid indices
                float iu = au * inv_du + uc;
                float iv = av * inv_dv + vc;

                // Hard in-bounds check (no clamping when out)
                if (iu < 0.0f || iu > (float)(NyB - 1) ||
                    iv < 0.0f || iv > (float)(NzB - 1))
                {
                    out_amp[i] = make_float2(0.0f, 0.0f);
                    continue;
                }

                int i0 = (int)floorf(iu);
                int j0 = (int)floorf(iv);
                int i1 = i0 + 1;
                int j1 = j0 + 1;

                // Clamp neighbours to the grid
                i0 = max(0, min(NyB - 1, i0));
                i1 = max(0, min(NyB - 1, i1));
                j0 = max(0, min(NzB - 1, j0));
                j1 = max(0, min(NzB - 1, j1));

                // Bilinear weights
                float fu = fminf(1.0f, fmaxf(0.0f, iu - (float)i0));
                float fv = fminf(1.0f, fmaxf(0.0f, iv - (float)j0));
                float w00 = (1.0f - fu)*(1.0f - fv);
                float w01 = (1.0f - fu)*fv;
                float w10 = fu*(1.0f - fv);
                float w11 = fu*fv;

                int r00 = i0 * NzB + j0;
                int r01 = i0 * NzB + j1;
                int r10 = i1 * NzB + j0;
                int r11 = i1 * NzB + j1;

                // Sample tau, phi
                float tau_s = w00 * tau[r00] + w01 * tau[r01] + w10 * tau[r10] + w11 * tau[r11];
                float phi_s = w00 * phi[r00] + w01 * phi[r01] + w10 * phi[r10] + w11 * phi[r11];

                // Sample E0 (complex)
                float2 e00 = E0[r00];
                float2 e01 = E0[r01];
                float2 e10 = E0[r10];
                float2 e11 = E0[r11];
                float2 e0s;
                e0s.x = w00*e00.x + w01*e01.x + w10*e10.x + w11*e11.x;
                e0s.y = w00*e00.y + w01*e01.y + w10*e10.y + w11*e11.y;

                // Depth fraction f in [0,1]
                float s_val = khat[0]*x + khat[1]*y + khat[2]*z;
                float f = (s_val - s_min) / denom;
                f = fminf(1.0f, fmaxf(0.0f, f));

                // Ein = E0 * exp(-f*tau) * exp(i*f*phi)
                float amp = __expf(-f * tau_s);
                float phase = f * phi_s;
                float sn, cs;
                __sincosf(phase, &sn, &cs);

                float2 scale; scale.x = amp * cs; scale.y = amp * sn;

                float2 outv;
                outv.x = e0s.x * scale.x - e0s.y * scale.y;
                outv.y = e0s.x * scale.y + e0s.y * scale.x;

                out_amp[i] = outv;
            }
        }
        ''';

        mod = hardware.raw_module(src)
        return mod.get_function('ein_bilinear_kernel')
    # -------------------------------------

    def _auto_select_beams(self, crystal, stage, M_max=2, F_rel_min=1e-3):
        """
        Select the M_max - 1 reflections most strongly excited by the
        forward beam.

        Enumerates reciprocal lattice vectors of the conventional cell inside
        the limiting sphere, drops reflections with |F_hkl| < F_rel_min *
        |F_000| (systematic absences), and ranks the rest by the excitation
        strength w_g = (k/2) |chi_g| / |s_g|, the first-order amplitude of
        beam g.  Ranking by |s_g| alone can put an absent reflection, e.g.
        (020) of a diamond-cubic crystal, ahead of an aligned (220).  The
        forward beam (g = 0) is always beam index 0.  Without the
        conventional basis on ``crystal`` the ranking falls back to |s_g|.

        Args:
            crystal: Crystal object providing lattice_matrix_conventional (3x3,
                rows = a, b, c in Angstrom), lattice_volume_conventional and
                the conventional basis (_lattice_atom_fractional_conventional,
                _species_conventional).
            stage: Stage object providing rotation (3x3).
            M_max (int): Maximum number of beams including the forward beam.
            F_rel_min (float): Absence threshold on |F_hkl| / |F_000|.

        Returns:
            list[dict]: Length-M list of beam descriptors, each containing:
                - "hkl": tuple (h, k, l)
                - "G": ndarray (3,), reciprocal lattice vector in crystallographic
                       convention (1/Angstrom, no 2pi).  Used for structure factor
                       phase: exp(-2*pi*i * G . r).
                - "k_vec": ndarray (3,), beam wavevector k0 + 2*pi*G in physics
                       convention (2*pi/lambda, 1/Angstrom, float64).
                - "excitation_error": float |s_g| in 1/Angstrom
                - "F_hkl": complex structure factor of the conventional cell
                       (None without a basis)
                - "excitation_strength": float w_g (None without a basis)
        """
        two_pi = 2.0 * np.pi
        lam_A = float(self._wavelength) * 1e10  # meters -> Angstrom
        k_mag = two_pi / lam_A  # 1/Angstrom

        # Incident wavevector in lab frame (along +x)
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        k0 = k_mag * k_hat  # (3,)

        # Lattice vectors in sample frame -> lab frame.
        # ``lattice_matrix_conventional`` holds the cartesian lattice vectors
        # (a, b, c) as its ROWS, so transposing it gives a matrix whose columns
        # are those vectors and ``stage.rotation`` can then be applied as a
        # left-multiply on each column.
        R_stage = np.asarray(stage.rotation, dtype=np.float64)
        lat_conv = np.asarray(crystal.lattice_matrix_conventional, dtype=np.float64)
        # Lattice vectors in lab frame, columns = (a, b, c)_lab.
        lat_lab = R_stage @ lat_conv.T

        V_cell = float(crystal.lattice_volume_conventional)
        # Reciprocal lattice vectors (1/A, no 2pi): b_i* = cross(a_j, a_k) / V.
        # Use COLUMNS of lat_lab (lat_lab[:, k]) as the cartesian a/b/c vectors.
        recip = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            recip[i] = np.cross(
                lat_lab[:, (i + 1) % 3], lat_lab[:, (i + 2) % 3]
            ) / V_cell

        # Enumerate candidate (h,k,l) within accessible range
        h_max = max(1, int(np.ceil(2.0 * k_mag / max(two_pi * np.linalg.norm(recip[0]), 1e-12))))
        k_max = max(1, int(np.ceil(2.0 * k_mag / max(two_pi * np.linalg.norm(recip[1]), 1e-12))))
        l_max = max(1, int(np.ceil(2.0 * k_mag / max(two_pi * np.linalg.norm(recip[2]), 1e-12))))
        h_max = min(h_max, 6)
        k_max = min(k_max, 6)
        l_max = min(l_max, 6)

        # Conventional basis for F_hkl: f0(|g|/2) + f' - i f'' per site.
        frac = getattr(crystal, "_lattice_atom_fractional_conventional", None)
        spc = getattr(crystal, "_species_conventional", None)
        have_basis = frac is not None and spc is not None and len(spc) > 0
        if have_basis:
            frac = np.asarray(frac, dtype=np.float64)
            spc = [str(s) for s in spc]
            f0_db = self.parse_f0_db_all('f0_WaasKirf.dat')
            f1f2_db = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')
            if any(s not in f0_db for s in spc):
                have_basis = False
        if have_basis:
            anom = np.array([complex(self.anomalous_term(self._energy, f1f2_db[s]))
                             if s in f1f2_db else 0j for s in spc])
            wk = np.array([np.asarray(f0_db[s], dtype=np.float64) for s in spc])

            def _F(hkl, g_mag):
                ss = (0.5 * g_mag) ** 2
                f0 = wk[:, 5] + np.sum(wk[:, :5] * np.exp(-wk[:, 6:11] * ss), axis=1)
                ph = np.exp(-2j * np.pi * (frac @ np.asarray(hkl, dtype=np.float64)))
                return complex(np.sum((f0 + anom) * ph))

            F_000 = abs(_F((0, 0, 0), 0.0))
            chi_pref = 2.8179403262e-5 * lam_A * lam_A / (np.pi * V_cell)
        else:
            warnings.warn("[_auto_select_beams] crystal has no conventional "
                          "basis; ranking by |s_g| without an F_hkl filter")

        candidates = []
        for h in range(-h_max, h_max + 1):
            for k in range(-k_max, k_max + 1):
                for l in range(-l_max, l_max + 1):
                    if h == 0 and k == 0 and l == 0:
                        continue
                    G_cryst = h * recip[0] + k * recip[1] + l * recip[2]
                    G_phys = two_pi * G_cryst
                    if np.linalg.norm(G_phys) > 2.0 * k_mag:
                        continue
                    k_g = k0 + G_phys
                    s_g = (np.dot(k_g, k_g) - k_mag ** 2) / (2.0 * k_mag)
                    F_g, w_g = None, None
                    if have_basis:
                        F_g = _F((h, k, l), float(np.linalg.norm(G_cryst)))
                        if abs(F_g) < F_rel_min * F_000:
                            continue
                        w_g = 0.5 * k_mag * chi_pref * abs(F_g) / max(abs(s_g), 1e-30)
                    candidates.append({
                        "hkl": (h, k, l),
                        "G": G_cryst.astype(np.float32),
                        "k_vec": k_g.astype(np.float64),
                        "excitation_error": float(abs(s_g)),
                        "F_hkl": F_g,
                        "excitation_strength": w_g,
                    })

        if have_basis:
            candidates.sort(key=lambda c: -c["excitation_strength"])
        else:
            candidates.sort(key=lambda c: c["excitation_error"])

        beams = [{
            "hkl": (0, 0, 0),
            "G": np.zeros(3, dtype=np.float32),
            "k_vec": k0.astype(np.float64),
            "excitation_error": 0.0,
            "cos_theta": 1.0,
        }]
        for c in candidates:
            if len(beams) >= M_max:
                break
            beams.append(c)
        # Annotate per-beam obliquity factor cos(theta_g) used by the
        # angular-spectrum propagator (Eq. 11 of the dynamical-method plan).
        for bd in beams:
            kv = np.asarray(bd["k_vec"], dtype=np.float64)
            kn = float(np.linalg.norm(kv))
            if kn > 0.0:
                bd["cos_theta"] = float(np.clip(np.dot(kv / kn, k_hat), -1.0, 1.0))
            else:
                bd["cos_theta"] = 1.0
        return beams

    def _auto_detect_beams(self, sample, stage, M_max=2,
                           n_subsample=10000, fft_N=128, s_min=0.2):
        """
        Auto-detect Bragg reflections from atom positions without crystal info.

        A random subsample of the atoms is binned on an fft_N^3 grid spanning
        the sample; FFT peaks are candidates.  A candidate is kept when the
        exact lattice sum over the subsample confirms it, |S(g)|/n >= s_min,
        with g refined on sub-bin stencils; aliases of reflections above the
        grid's Nyquist frequency fail this test.  The confirmed reflections
        with the smallest excitation error are selected.  Only 0.25/d_nn <=
        |g| < the grid's Nyquist frequency is searched.  Without a confirmed reflection
        (e.g. amorphous material) the forward beam alone is returned, with a
        RuntimeWarning.

        Args:
            sample: Chunked sample object.
            stage: Stage object with rotation (3x3) and translation (3,).
            M_max (int): Maximum number of beams including the forward beam.
            n_subsample (int): Maximum atoms used for the FFT and the sums.
            fft_N (int): Number of bins per dimension for the density grid.
            s_min (float): Minimum |S(g)|/n of a confirmed reflection,
                raised to twice the largest noise value expected over the
                search, 2 sqrt(ln(27 fft_N^3) / n); a crystal gives 0.5-1.

        Returns:
            list[dict]: Same format as _auto_select_beams.

        Raises:
            ValueError: grid voxels exceed 0.35 of the nearest-neighbour
                distance (Cu on 128^3: samples wider than ~100 A), so the
                low-order reflections are not resolved; pass crystal= or
                g_vectors= instead.
        """
        two_pi = 2.0 * np.pi
        lam_A = float(self._wavelength) * 1e10
        k_mag = two_pi / lam_A

        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        k0 = k_mag * k_hat

        forward_beam = {
            "hkl": (0, 0, 0),
            "G": np.zeros(3, dtype=np.float32),
            "k_vec": k0.astype(np.float64),
            "excitation_error": 0.0,
            "cos_theta": 1.0,
        }

        def forward_only(reason):
            warnings.warn(f"[beam] beam auto-detection: {reason}; running with the forward beam only. "
                          f"Pass crystal= or g_vectors= for a dynamical beam set.", RuntimeWarning)
            return [forward_beam]

        N = int(fft_N)
        # Voxels up to 0.35 d_nn resolve reflections with d >= 0.7 d_nn
        # (fcc 111/200, bcc 110, diamond 111/220/311); the grid spans the
        # extent plus 5 % per side.
        d_nn = self._estimate_nearest_neighbor_distance(sample) or 2.0
        extent_max = 0.35 * d_nn * N / 1.1

        R = stage.rotation.astype(np.float64)
        T = stage.translation.astype(np.float64)
        positions = []
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            pos = np.asarray(sample.load_chunk_positions(cid, use_gpu=False), dtype=np.float64)
            if pos.size == 0:
                continue
            pos = pos @ R.T + T
            lo = np.minimum(lo, pos.min(axis=0))
            hi = np.maximum(hi, pos.max(axis=0))
            if np.any(hi - lo > extent_max):
                raise ValueError(
                    f"[beam] beam auto-detection cannot resolve the lattice: the sample spans more than "
                    f"{extent_max:.0f} A, so a {N}^3 grid has voxels above 0.35 d_nn = {0.35 * d_nn:.2f} A "
                    f"(d_nn = {d_nn:.2f} A). Pass crystal= or g_vectors= to atomic_scattering_dynamical.")
            positions.append(pos)

        if not positions:
            return forward_only("the sample holds no atoms")

        all_pos = np.concatenate(positions, axis=0)
        if len(all_pos) > n_subsample:
            rng = np.random.default_rng(42)
            pos_sub = all_pos[rng.choice(len(all_pos), n_subsample, replace=False)]
        else:
            pos_sub = all_pos

        # Bin atoms into a 3D density grid
        extent = np.maximum(hi - lo, 1.0)
        pad = 0.05 * extent
        grid_min = lo - pad
        grid_extent = extent + 2.0 * pad

        frac = (pos_sub - grid_min) / grid_extent  # 0..1
        ijk = np.clip((frac * N).astype(np.int64), 0, N - 1)
        density = np.zeros((N, N, N), dtype=np.float64)
        np.add.at(density, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)

        F_mag = np.abs(np.fft.fftn(density))
        F_mag[0, 0, 0] = 0.0  # remove DC

        # Reciprocal-space coordinates (1/Angstrom, crystallographic convention)
        dx = grid_extent / N  # real-space pixel size per axis
        freq = [np.fft.fftfreq(N, d=dx[i]) for i in range(3)]

        threshold = 0.3 * F_mag.max()
        if threshold < 1e-12:
            return forward_only("the density grid is flat")

        # |g| >= 0.25 / d_nn: the sample's shape transform around g = 0 is not a
        # reflection; d up to 4 d_nn stays in (layered and superlattice cells).
        g_min = 0.25 / d_nn
        GX, GY, GZ = np.meshgrid(freq[0], freq[1], freq[2], indexing='ij')
        G_phys_mag_sq = (two_pi ** 2) * (GX * GX + GY * GY + GZ * GZ)
        four_k_sq = (2.0 * k_mag) ** 2

        peak_mask = ((F_mag > threshold) & (G_phys_mag_sq > (two_pi * g_min) ** 2)
                     & (G_phys_mag_sq < four_k_sq))
        peak_idx = np.argwhere(peak_mask)
        if len(peak_idx) == 0:
            return forward_only("no FFT peak within reach of the beam")

        # Peaks in order of excitation error at the bin centre.  An exact lattice
        # sum over the subsample confirms each one, with g climbed on 3^3
        # stencils of 1/3, 1/9 and 1/27 of the FFT bin.  The bin nearest a
        # reflection lies within half a bin of it, so its |s| is within margin
        # of the reflection's; the search stops once no untested peak can beat
        # the selection, or after 512 peaks (a crystal confirms its near-Bragg
        # reflections within the first few; noise never confirms).
        g_bin = np.stack([freq[0][peak_idx[:, 0]], freq[1][peak_idx[:, 1]], freq[2][peak_idx[:, 2]]], axis=1)
        k_bin = k0[None, :] + two_pi * g_bin
        s_bin = np.abs(np.sum(k_bin * k_bin, axis=1) - k_mag ** 2) / (2.0 * k_mag)
        pos_c = pos_sub - pos_sub.mean(axis=0)
        # Random-phase sums have |S|/n ~ Rayleigh(1/sqrt(2n)); the largest of
        # the ~27 N^3 values the search can visit stays below s_floor / 2.
        s_floor = 2.0 * math.sqrt(math.log(27.0 * N ** 3) / len(pos_c))
        s_min = max(float(s_min), s_floor)
        bin_g = 1.0 / grid_extent
        margin = 0.5 * two_pi * float(np.linalg.norm(bin_g))
        offs = np.stack(np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0],
                                    indexing="ij"), axis=-1).reshape(-1, 3)
        n_keep = max(0, int(M_max) - 1)
        if n_keep == 0:
            return [forward_beam]
        candidates = []
        tested = 0
        for i in np.argsort(s_bin)[:512]:
            if len(candidates) >= n_keep and s_bin[i] - margin > candidates[n_keep - 1][3]:
                break
            tested += 1
            ix, iy, iz = (int(v) for v in peak_idx[i])
            g_cryst = g_bin[i].astype(np.float64)
            S = 0.0
            for step in (bin_g / 3.0, bin_g / 9.0, bin_g / 27.0):
                for _ in range(4):       # climb until the stencil centre (13) is the maximum
                    gs = g_cryst[None, :] + offs * step[None, :]
                    S_all = np.abs(np.exp(-1j * two_pi * (pos_c @ gs.T)).mean(axis=0))
                    j = int(np.argmax(S_all))
                    g_cryst, S = gs[j], float(S_all[j])
                    if j == 13:
                        break
            if S < s_min or np.linalg.norm(g_cryst) < g_min:
                continue
            # Neighbouring bins of one reflection: keep the larger lattice sum.
            dup = [n for n, c in enumerate(candidates) if np.all(np.abs(g_cryst - c[0]) < 0.5 * bin_g)]
            if dup:
                if S <= candidates[dup[0]][4]:
                    continue
                del candidates[dup[0]]
            k_g = k0 + two_pi * g_cryst
            s_g = (np.dot(k_g, k_g) - k_mag ** 2) / (2.0 * k_mag)
            candidates.append((g_cryst, (ix, iy, iz), k_g, float(abs(s_g)), S))
            candidates.sort(key=lambda c: c[3])

        if not candidates:
            return forward_only(f"none of {tested} FFT peaks is confirmed by an exact lattice sum "
                                f"(|S|/n < {s_min:g})")

        beams = [forward_beam]
        for g_cryst, hkl, k_g, s_abs, _ in candidates[:n_keep]:
            beams.append({
                "hkl": hkl,
                "G": g_cryst.astype(np.float32),
                "k_vec": k_g.astype(np.float64),
                "excitation_error": s_abs,
            })
        for bd in beams:
            kv = np.asarray(bd["k_vec"], dtype=np.float64)
            kn = float(np.linalg.norm(kv))
            if kn > 0.0:
                bd["cos_theta"] = float(np.clip(np.dot(kv / kn, k_hat), -1.0, 1.0))
            else:
                bd["cos_theta"] = 1.0
        self._log("normal",
                  f"[beam] auto-detected {len(beams) - 1} reflection(s): {len(candidates)} confirmed of "
                  f"{tested} tested ({len(peak_idx)} FFT peaks), {g_min:.2f} <= |g| < "
                  f"{float(np.min(0.5 / dx)):.2f} 1/A searched on a {N}^3 grid over {float(np.max(extent)):.0f} A")
        return beams

    @staticmethod
    def _beams_from_g_vectors(g_vectors, k0, k_mag):
        """
        Build beam descriptors from user-supplied G vectors.

        Args:
            g_vectors: Iterable of (3,) arrays, each a reciprocal-lattice
                vector in crystallographic convention (1/Angstrom, no 2pi).
            k0: ndarray (3,), incident wavevector (2pi/lambda, 1/Angstrom).
            k_mag: float, |k0|.

        Returns:
            list[dict]: Beam descriptors (forward beam + one per g_vector).
        """
        two_pi = 2.0 * np.pi
        # Reference forward direction (unit) for the cos(theta) calculation.
        k0_arr = np.asarray(k0, dtype=np.float64)
        k0_norm = float(np.linalg.norm(k0_arr))
        k_hat = k0_arr / k0_norm if k0_norm > 0.0 else np.array([1.0, 0.0, 0.0])
        beams = [{
            "hkl": (0, 0, 0),
            "G": np.zeros(3, dtype=np.float32),
            "k_vec": k0_arr.astype(np.float64),
            "excitation_error": 0.0,
            "cos_theta": 1.0,
        }]
        for i, g in enumerate(g_vectors):
            g = np.asarray(g, dtype=np.float64)
            g_phys = two_pi * g
            k_g = k0_arr + g_phys
            s_g = (np.dot(k_g, k_g) - k_mag ** 2) / (2.0 * k_mag)
            kgn = float(np.linalg.norm(k_g))
            ct = float(np.clip(np.dot(k_g / kgn, k_hat), -1.0, 1.0)) if kgn > 0.0 else 1.0
            beams.append({
                "hkl": (i + 1, 0, 0),
                "G": g.astype(np.float32),
                "k_vec": k_g.astype(np.float64),
                "excitation_error": float(abs(s_g)),
                "cos_theta": ct,
            })
        return beams

    @staticmethod
    def _consistent_carriers(beam_info):
        """
        Copies of the beam descriptors with k_vec = k_0 + 2 pi G (1/A,
        float64): k_0 the forward beam's carrier, G the stored (float32) vector
        the chi_g maps are deposited with and pass 2 phases with.  A k_vec
        formed from G before its rounding differs from that by up to 2 pi
        times one float32 step of G, which the dephasing rate and the
        propagation step read as an excitation error.  The forward beam is
        unchanged.

        Args:
            beam_info: list of beam dicts, forward beam (G = 0) first.

        Returns:
            list[dict]: new dicts; other keys as given.
        """
        G0 = np.asarray(beam_info[0]["G"], dtype=np.float64)
        k0 = np.asarray(beam_info[0]["k_vec"], dtype=np.float64) - 2.0 * np.pi * G0
        out = []
        for bd in beam_info:
            nb = dict(bd)
            nb["k_vec"] = k0 + 2.0 * np.pi * np.asarray(bd["G"], dtype=np.float64)
            out.append(nb)
        return out

    def _build_structure_factor_maps_gpu(self, sample, stage, slice_edges_A,
                                         beam_info, kernel_radius=0,
                                         born_convention=False,
                                         periodic=False):
        """
        Build per-slice complex structure-factor maps for each unique delta-g
        vector needed by the beam coupling matrix.

        For M beams with reciprocal lattice vectors g_0..g_{M-1}, coupling
        element A_{ab} needs chi_{g_a - g_b}.  Every atom is deposited on the
        transverse beam grid by TSC interpolation with complex weight
        f(|delta_g|) * exp(-2*pi*i * delta_g . r_atom), once per unique
        delta_g.  A map is therefore the slowly varying envelope coefficient
        and the grid need not resolve atomic positions: a pitch of many
        interatomic spacings averages many atoms per voxel and gives smooth
        maps; a pitch below ~3 NN distances gives spiky (bimodal) maps.
        f(|delta_g|) is the Waasmaier-Kirfel f0 at s = |delta_g| / 2
        (delta_g crystallographic, 1/A, no 2 pi) plus f' + i f''.

        Deposition runs on the GPU (cupyx.scatter_add); the atom phase is
        formed in float64 so mm-scale positions keep sub-0.01 rad accuracy.

        Normalization conventions:

        - ``born_convention=False`` (legacy column-integral form): prefactor
          r_e * lambda^2 / (2 * pi * du * dv), paired with a transmission
          step exp(i * k * chi) with no dz factor.

        - ``born_convention=True`` (voxel-density form, Eq. 7): per-slice
          prefactor r_e * lambda^2 / (pi * du * dv * dz_k); the transmission
          step then carries the explicit dz.

        Args:
            sample: Chunked sample object.
            stage: Stage object with rotation and translation.
            slice_edges_A: (n_slices+1,) depth edges in Angstrom.
            beam_info: List of beam descriptors from _auto_select_beams.
            kernel_radius: Gaussian blur radius in pixels (0 = off).
            born_convention: Use the per-slice voxel-density normalization.
            periodic: Wrap TSC taps modulo the grid (periodic transverse
                cell) instead of dropping taps that fall off the grid.

        Returns:
            dict: (a, b) -> list of n_slices complex64 NumPy arrays (NyB, NzB).
        """
        if cp is None:
            raise RuntimeError("CuPy is required for _build_structure_factor_maps_gpu.")
        import cupyx

        M = len(beam_info)
        nS = int(len(slice_edges_A) - 1)
        r_e_A = 2.81794092e-5
        lam_A = float(self._wavelength) * 1e10
        two_pi = 2.0 * np.pi

        du, dv = float(self._beam_du), float(self._beam_dv)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        A_pix_A2 = du * dv
        C = (r_e_A * lam_A * lam_A) / (two_pi * A_pix_A2)
        edges_arr = np.asarray(slice_edges_A, dtype=np.float64)
        if nS > 0:
            dz_per_slice = np.diff(edges_arr)
            dz_per_slice = np.where(dz_per_slice > 0.0, dz_per_slice, 1.0)
        else:
            dz_per_slice = np.ones(0)
        C_born = (r_e_A * lam_A * lam_A) / (np.pi * A_pix_A2 * dz_per_slice)

        # Unique delta_g vectors; (a, b) pairs sharing a delta_g share a map.
        pair_dg = {}
        for a in range(M):
            for b in range(M):
                pair_dg[(a, b)] = (np.asarray(beam_info[a]["G"], np.float64)
                                   - np.asarray(beam_info[b]["G"], np.float64))
        uniq = {}
        alias = {}
        for key, dg in pair_dg.items():
            t = tuple(np.round(dg, 9))
            if t not in uniq:
                uniq[t] = key
            alias[key] = uniq[t]
        rep_keys = list(uniq.values())

        f1f2_dict = self.parse_f1f2_db_all("f1f2_CromerLiberman.dat")
        f0_params_dict = self.parse_f0_db_all('f0_WaasKirf.dat')
        f0_zero_dict = self._build_f0_zero_dict(f0_params_dict)

        def _f_element(el_s, dg_mag):
            """f0(s = |dg|/2) + f' - i f'' for one element (sign flipped by caller)."""
            tbl = f1f2_dict.get(el_s)
            if tbl is not None:
                cplx = self.get_f1f2_from_params(self._energy, tbl)
                f1, f2 = float(cplx.real), float(cplx.imag)
            else:
                f1, f2 = 0.0, 0.0
            if dg_mag < 1e-10:
                f0 = float(f0_zero_dict.get(el_s, 0.0))
            else:
                params = f0_params_dict.get(el_s)
                if params is None:
                    f0 = 0.0
                else:
                    ss = (0.5 * dg_mag) ** 2
                    f0 = float(params[5])
                    for ii in range(5):
                        f0 += float(params[ii]) * np.exp(-float(params[6 + ii]) * ss)
            return complex(f0 + f1, -f2)

        R = np.asarray(stage.rotation, dtype=np.float64)
        T = np.asarray(stage.translation, dtype=np.float64)
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        R_g = cp.asarray(R)
        T_g = cp.asarray(T)
        e1_g = cp.asarray(np.asarray(self._beam_e1, dtype=np.float64))
        e2_g = cp.asarray(np.asarray(self._beam_e2, dtype=np.float64))
        kh_g = cp.asarray(k_hat)
        edges_g = cp.asarray(edges_arr)
        uc = float(self._beam_uc)
        vc = float(self._beam_vc)

        acc_re = {key: cp.zeros((nS, NyB, NzB), dtype=cp.float32) for key in rep_keys}
        acc_im = {key: cp.zeros((nS, NyB, NzB), dtype=cp.float32) for key in rep_keys}

        def _tsc_w(d):
            w = cp.zeros_like(d)
            m0 = d <= 0.5
            w[m0] = 0.75 - d[m0] * d[m0]
            m1 = (~m0) & (d <= 1.5)
            t = 1.5 - d[m1]
            w[m1] = 0.5 * t * t
            return w

        for cid in range(1, int(sample.chunk_total or 0) + 1):
            spc = np.asarray(sample.load_chunk_species(cid, use_gpu=False))
            pos = sample.load_chunk_positions(cid, use_gpu=False)
            if pos is None or pos.size == 0:
                continue
            pos_g = cp.asarray(pos, dtype=cp.float64) @ R_g.T + T_g
            au = pos_g @ e1_g
            av = pos_g @ e2_g
            sv = pos_g @ kh_g
            iu = (au / du + uc).astype(cp.float32)
            iv = (av / dv + vc).astype(cp.float32)
            k_idx = cp.clip(cp.searchsorted(edges_g, sv, side="right") - 1,
                            0, nS - 1).astype(cp.int64)
            del au, av, sv

            if not periodic:
                inb = ((iu >= -1.5) & (iu <= NyB + 0.5)
                       & (iv >= -1.5) & (iv <= NzB + 0.5))
                if not bool(inb.any()):
                    del inb, pos_g, iu, iv, k_idx
                    continue
                if not bool(inb.all()):
                    iu = iu[inb]
                    iv = iv[inb]
                    k_idx = k_idx[inb]
                    pos_g = pos_g[inb]
                    spc = spc[cp.asnumpy(inb)]
                del inb

            uniq_el, el_codes = np.unique(spc, return_inverse=True)
            codes_g = cp.asarray(el_codes.astype(np.int32))

            ic = cp.floor(iu + 0.5).astype(cp.int64)
            jc = cp.floor(iv + 0.5).astype(cp.int64)
            wu = [_tsc_w(cp.abs(iu - (ic + dxo).astype(cp.float32)))
                  for dxo in (-1, 0, 1)]
            wv = [_tsc_w(cp.abs(iv - (jc + dyo).astype(cp.float32)))
                  for dyo in (-1, 0, 1)]

            for key in rep_keys:
                dg = pair_dg[key]
                dg_mag = float(np.linalg.norm(dg))
                ftab = np.array([_f_element(str(el), dg_mag) for el in uniq_el],
                                dtype=np.complex64)
                f_at = cp.asarray(ftab)[codes_g]
                if dg_mag < 1e-10:
                    w_c = f_at
                else:
                    ph = -two_pi * (pos_g @ cp.asarray(dg))
                    w_c = f_at * cp.exp(1j * ph).astype(cp.complex64)
                    del ph
                w_re = cp.ascontiguousarray(w_c.real).astype(cp.float32)
                w_im = cp.ascontiguousarray(w_c.imag).astype(cp.float32)
                del w_c
                out_re = acc_re[key].ravel()
                out_im = acc_im[key].ravel()
                for di, dxo in enumerate((-1, 0, 1)):
                    ii = ic + dxo
                    for dj, dyo in enumerate((-1, 0, 1)):
                        jj = jc + dyo
                        fac = wu[di] * wv[dj]
                        if periodic:
                            flat = (k_idx * NyB + cp.mod(ii, NyB)) * NzB + cp.mod(jj, NzB)
                            cupyx.scatter_add(out_re, flat, w_re * fac)
                            cupyx.scatter_add(out_im, flat, w_im * fac)
                        else:
                            ok = ((ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB)
                                  & (fac > 0))
                            flat = ((k_idx * NyB + ii) * NzB + jj)[ok]
                            cupyx.scatter_add(out_re, flat, (w_re * fac)[ok])
                            cupyx.scatter_add(out_im, flat, (w_im * fac)[ok])
                del w_re, w_im, f_at
            del pos_g, iu, iv, k_idx, ic, jc, wu, wv, codes_g
            cp.get_default_memory_pool().free_all_blocks()

        result = {}
        for key in rep_keys:
            maps = (acc_re[key] + 1j * acc_im[key]).astype(cp.complex64)
            if born_convention:
                maps = maps * cp.asarray(C_born, dtype=cp.float32)[:, None, None]
            else:
                maps = maps * np.float32(C)
            if int(kernel_radius) > 0:
                rad = int(kernel_radius)
                sig = max(1e-6, rad / 2.0)
                y, x = np.ogrid[-rad:rad + 1, -rad:rad + 1]
                kern = np.exp(-(x * x + y * y) / (2.0 * sig * sig)).astype(np.float32)
                kern /= max(kern.sum(), 1e-20)
                Fk = _centred_kernel_fft(cp.asarray(kern), (NyB, NzB), cp)
                maps = cp.fft.ifft2(cp.fft.fft2(maps, axes=(1, 2)) * Fk[None],
                                    axes=(1, 2)).astype(cp.complex64)
            maps_h = cp.asnumpy(maps.astype(cp.complex64))
            result[key] = [np.ascontiguousarray(maps_h[k]) for k in range(nS)]
            del maps
        for key, rep in alias.items():
            if key not in result:
                result[key] = result[rep]
        del acc_re, acc_im
        cp.get_default_memory_pool().free_all_blocks()
        return result

    @staticmethod
    def build_beam_coupling_kernel():
        """
        Build a CUDA kernel for 2x2 beam coupling via matrix exponential.

        The kernel applies the exact closed-form 2x2 matrix exponential
        of the coupling matrix M = i*k*dz * [[chi0, chi_mh], [chi_h, chi0]]
        to update the two beam wavefields E0, E1 at each grid point.

        Returns:
            cupy.RawKernel: Compiled kernel "beam_couple_2x2_kernel".
        """
        if cp is None:
            raise RuntimeError("CuPy is required for beam coupling kernel.")

        src = r'''
        #ifndef __CUDACC_RTC__
        #include <math.h>
        #endif

        __device__ __forceinline__ float2 cmul(float2 a, float2 b) {
            return make_float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
        }
        __device__ __forceinline__ float2 cadd(float2 a, float2 b) {
            return make_float2(a.x + b.x, a.y + b.y);
        }
        __device__ __forceinline__ float2 cexp(float2 z) {
            float er = expf(z.x);
            float s, c;
            __sincosf(z.y, &s, &c);
            return make_float2(er * c, er * s);
        }
        __device__ __forceinline__ float2 csqrt(float2 z) {
            float r = sqrtf(z.x*z.x + z.y*z.y);
            float mag = sqrtf(r);
            if (mag < 1e-30f) return make_float2(0.0f, 0.0f);
            float angle = atan2f(z.y, z.x) * 0.5f;
            float s, c;
            __sincosf(angle, &s, &c);
            return make_float2(mag * c, mag * s);
        }
        __device__ __forceinline__ float2 ccosh(float2 z) {
            float2 ez = cexp(z);
            float2 emz = cexp(make_float2(-z.x, -z.y));
            return make_float2(0.5f*(ez.x + emz.x), 0.5f*(ez.y + emz.y));
        }
        __device__ __forceinline__ float2 csinh(float2 z) {
            float2 ez = cexp(z);
            float2 emz = cexp(make_float2(-z.x, -z.y));
            return make_float2(0.5f*(ez.x - emz.x), 0.5f*(ez.y - emz.y));
        }
        __device__ __forceinline__ float2 cdiv(float2 a, float2 b) {
            float denom = b.x*b.x + b.y*b.y;
            if (denom < 1e-30f) return make_float2(0.0f, 0.0f);
            float inv = 1.0f / denom;
            return make_float2((a.x*b.x + a.y*b.y) * inv,
                               (a.y*b.x - a.x*b.y) * inv);
        }

        // Slice transmission for two coupled beams.  The Takagi-Taupin row
        // for beam m reads  (s_m . grad) E_m = i (k/2) sum_n chi_{m-n} E_n
        // along the beam's own direction s_m.  Stepping every beam by the
        // same dz along the multislice axis means row m advances a path
        // dz / cos(theta_m), so row m carries the obliquity factor
        // ob_m = 1 / cos(theta_m):
        //     M = i * k_dz * [[ob0*c0, ob0*cmh], [ob1*ch, ob1*c0]]
        // The diagonal is no longer degenerate, so the general closed form
        // exp(M) = e^{tr/2} (cosh w I + sinh(w)/w N),  N = M - (tr/2) I,
        // w^2 = ((m00-m11)/2)^2 + m01*m10, is used.  ob0 = ob1 = 1
        // reproduces the previous kernel.
        extern "C" __global__
        void beam_couple_2x2_kernel(
            float2* __restrict__ E0,
            float2* __restrict__ E1,
            const float2* __restrict__ chi0,
            const float2* __restrict__ chi_h,
            const float2* __restrict__ chi_mh,
            const float  k_dz,
            const float  ob0,
            const float  ob1,
            const int    N
        )
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= N) return;

            float2 e0 = E0[idx];
            float2 e1 = E1[idx];
            float2 c0  = chi0[idx];
            float2 ch  = chi_h[idx];
            float2 cmh = chi_mh[idx];

            const float k0 = k_dz * ob0;
            const float k1 = k_dz * ob1;
            float2 m00 = make_float2(-c0.y  * k0, c0.x  * k0);
            float2 m01 = make_float2(-cmh.y * k0, cmh.x * k0);
            float2 m10 = make_float2(-ch.y  * k1, ch.x  * k1);
            float2 m11 = make_float2(-c0.y  * k1, c0.x  * k1);

            float2 half_tr = make_float2(0.5f * (m00.x + m11.x), 0.5f * (m00.y + m11.y));
            float2 dd      = make_float2(0.5f * (m00.x - m11.x), 0.5f * (m00.y - m11.y));

            // w^2 = dd^2 + m01*m10
            float2 dd2 = cmul(dd, dd);
            float2 od  = cmul(m01, m10);
            float2 w2 = make_float2(dd2.x + od.x, dd2.y + od.y);
            float2 w = csqrt(w2);
            float2 exp_ht = cexp(half_tr);

            float w_mag = sqrtf(w.x*w.x + w.y*w.y);
            float2 cosh_w, sinhw_over_w;
            if (w_mag < 1e-6f) {
                cosh_w = make_float2(1.0f + 0.5f * w2.x, 0.5f * w2.y);
                sinhw_over_w = make_float2(1.0f + (w2.x / 6.0f), w2.y / 6.0f);
            } else {
                cosh_w = ccosh(w);
                float2 sinh_w = csinh(w);
                sinhw_over_w = cdiv(sinh_w, w);
            }

            float2 sd = cmul(sinhw_over_w, dd);
            float2 R00 = cmul(exp_ht, make_float2(cosh_w.x + sd.x, cosh_w.y + sd.y));
            float2 R11 = cmul(exp_ht, make_float2(cosh_w.x - sd.x, cosh_w.y - sd.y));
            float2 R01 = cmul(exp_ht, cmul(sinhw_over_w, m01));
            float2 R10 = cmul(exp_ht, cmul(sinhw_over_w, m10));

            E0[idx] = cadd(cmul(R00, e0), cmul(R01, e1));
            E1[idx] = cadd(cmul(R10, e0), cmul(R11, e1));
        }
        ''';

        mod = hardware.raw_module(src)
        return mod.get_function('beam_couple_2x2_kernel')

    def _beam_transmission_step_gpu(self, E_beams, chi_maps_slice, k_A,
                                    obliquity=None):
        """
        Apply per-pixel matrix-exponential transmission step (Eq. 10 of the
        dynamical-method plan) on GPU.

        ``obliquity`` holds 1/cos(theta_m) per beam, theta_m the angle between
        beam m's carrier and the multislice axis: the Takagi-Taupin row for
        beam m advances along its own direction, so a step dz along the axis
        is a path dz/cos(theta_m) for that beam.  None means all ones.

        For M=1: applies the scalar update E0 *= exp(i*k_A*ob0*chi0).
        For M=2: applies the closed-form 2x2 matrix exponential of
                 i*k_A*[[ob0*chi0, ob0*chi_-h], [ob1*chi_h, ob1*chi0]].
        For M>2: per-pixel exp(i*k_A*diag(ob)*X), X_ab = chi_{g_a - g_b},
                 by scaling and squaring of a degree-12 Taylor polynomial
                 (complex128, batched over pixels).

        Note on units: ``k_A`` should equal ``k * dz`` for true voxel-density
        chi maps (born_convention=True in _build_structure_factor_maps_gpu).
        For legacy column-integral chi maps, ``k_A`` should equal ``k`` only
        (with no dz factor); the dz is already absorbed into the chi values.

        Args:
            E_beams: list of M CuPy arrays, each (NyB, NzB) complex64.
            chi_maps_slice: dict mapping (a,b) -> complex64 GPU array (NyB, NzB).
            k_A: float, transmission-step phase prefactor.

        Returns:
            list of M CuPy arrays (modified in-place, also returned).
        """
        M = len(E_beams)
        if obliquity is None:
            ob = [1.0] * M
        else:
            ob = [float(o) for o in obliquity]
            if len(ob) != M:
                raise ValueError("obliquity must have one entry per beam")

        if M == 1:
            chi0 = chi_maps_slice[(0, 0)]
            if not isinstance(chi0, cp.ndarray):
                chi0 = cp.asarray(chi0, dtype=cp.complex64)
            arg = (1j * (k_A * ob[0]) * chi0).astype(cp.complex64)
            E_beams[0] = (E_beams[0] * cp.exp(arg)).astype(cp.complex64)
            return E_beams

        if M == 2:
            if not hasattr(self, '_beam_couple_kernel_cache'):
                self._beam_couple_kernel_cache = self.build_beam_coupling_kernel()
            kernel = self._beam_couple_kernel_cache

            NyB, NzB = E_beams[0].shape
            N = NyB * NzB

            chi0 = chi_maps_slice[(0, 0)]
            chi_h = chi_maps_slice[(1, 0)]
            chi_mh = chi_maps_slice[(0, 1)]

            if not isinstance(chi0, cp.ndarray):
                chi0 = cp.asarray(chi0, dtype=cp.complex64)
            if not isinstance(chi_h, cp.ndarray):
                chi_h = cp.asarray(chi_h, dtype=cp.complex64)
            if not isinstance(chi_mh, cp.ndarray):
                chi_mh = cp.asarray(chi_mh, dtype=cp.complex64)

            E0_flat = E_beams[0].ravel()
            E1_flat = E_beams[1].ravel()

            block = 256
            grid = (N + block - 1) // block
            kernel(
                (grid,), (block,),
                (E0_flat, E1_flat,
                 chi0.ravel(), chi_h.ravel(), chi_mh.ravel(),
                 np.float32(k_A), np.float32(ob[0]), np.float32(ob[1]),
                 np.int32(N))
            )
            E_beams[0] = E0_flat.reshape(NyB, NzB)
            E_beams[1] = E1_flat.reshape(NyB, NzB)
            return E_beams

        NyB, NzB = E_beams[0].shape
        N = NyB * NzB
        chi_flat = {}
        for key in [(a, b) for a in range(M) for b in range(M)]:
            c = chi_maps_slice[key]
            if not isinstance(c, cp.ndarray):
                c = cp.asarray(c, dtype=cp.complex64)
            chi_flat[key] = c.ravel()
        E_flat = [E.ravel() for E in E_beams]
        eye = cp.eye(M, dtype=cp.complex128)
        blk = 1 << 18
        out = [cp.empty(N, dtype=cp.complex64) for _ in range(M)]
        for p0 in range(0, N, blk):
            p1 = min(N, p0 + blk)
            A = cp.empty((p1 - p0, M, M), dtype=cp.complex128)
            for a in range(M):
                for b in range(M):
                    A[:, a, b] = (1j * float(k_A) * ob[a]) * \
                        chi_flat[(a, b)][p0:p1].astype(cp.complex128)
            nrm = float(cp.max(cp.sum(cp.abs(A), axis=2)))
            s = int(np.ceil(np.log2(nrm / 0.25))) if nrm > 0.25 else 0
            if s > 0:
                A *= 0.5 ** s
            R = cp.broadcast_to(eye, A.shape).copy()
            T = R.copy()
            for n in range(1, 13):
                T = cp.matmul(T, A) / n
                R += T
            for _ in range(s):
                R = cp.matmul(R, R)
            v = cp.stack([E_flat[m][p0:p1].astype(cp.complex128) for m in range(M)], axis=1)
            v = cp.matmul(R, v[:, :, None])[:, :, 0]
            for m in range(M):
                out[m][p0:p1] = v[:, m].astype(cp.complex64)
            del A, R, T, v
        for m in range(M):
            E_beams[m] = out[m].reshape(NyB, NzB)
        return E_beams

    def _asp_periodic_gpu(self, field, dy_m, dz_pix_m, z_m, kernel,
                          k_g_axis, k_g_perp_y, k_g_perp_z):
        """
        Unpadded angular-spectrum step on a periodic transverse cell.

        Same transfer function as _angular_spectrum_propagate_gpu, applied on
        the bare FFT grid so the field wraps: the transverse cell is a
        periodic supercell (plane-wave / laterally infinite crystal).

        Args:
            field: complex (N0, N1) CuPy array, axis0 = e1/u, axis1 = e2/v.
            dy_m: pitch along axis1 (metres), pairs with k_g_perp_y.
            dz_pix_m: pitch along axis0 (metres), pairs with k_g_perp_z.
            z_m: propagation distance (metres).
            kernel: prop_mul_kernel handle.
            k_g_axis, k_g_perp_y, k_g_perp_z: carrier components (rad/m).

        Returns:
            complex64 CuPy array (N0, N1).
        """
        F0 = cp.asarray(field, dtype=cp.complex64)
        N0, N1 = int(F0.shape[0]), int(F0.shape[1])
        k = 2.0 * np.pi / float(self._wavelength)
        ky = (2.0 * np.pi) * cp.fft.fftfreq(N1, d=float(dy_m)).astype(cp.float32)
        kz = (2.0 * np.pi) * cp.fft.fftfreq(N0, d=float(dz_pix_m)).astype(cp.float32)
        Fp = cp.fft.fft2(F0)
        block = (16, 16)
        grid = ((N1 + block[0] - 1) // block[0],
                (N0 + block[1] - 1) // block[1])
        kz0, ph0, ph_ev = self._propagator_phases(k, z_m, k_g_axis, k_g_perp_y, k_g_perp_z)
        kernel(grid, block,
               (ky, kz, cp.float32(k), cp.float32(z_m),
                np.int32(N1), np.int32(N0), Fp,
                cp.float32(k_g_perp_y), cp.float32(k_g_perp_z),
                kz0, ph0, ph_ev))
        return cp.fft.ifft2(Fp).astype(cp.complex64)

    def _spectral_taper_gpu(self, field, frac):
        """
        Cosine-squared low-pass on the top (1 - frac) of the transverse
        spectrum of an envelope field (both axes).  Suppresses the
        grid-Nyquist ringing that a hard edge (slit, crystal boundary)
        seeds in the split-step scheme; content below frac * f_Nyquist is
        untouched.
        """
        frac = float(frac)
        if frac >= 1.0:
            return field
        F = cp.fft.fft2(cp.asarray(field, dtype=cp.complex64))
        for axis, n in ((0, F.shape[0]), (1, F.shape[1])):
            if n < 4:
                continue
            f = cp.abs(cp.fft.fftfreq(n)) * 2.0          # 0..1 in units of f_Nyquist
            w = cp.ones(n, dtype=cp.float32)
            m = f > frac
            w[m] = cp.cos(0.5 * cp.pi * (f[m] - frac) / max(1.0 - frac, 1e-6)) ** 2
            F *= w.reshape((-1, 1) if axis == 0 else (1, -1))
        return cp.fft.ifft2(F).astype(cp.complex64)

    def _beam_propagation_step_gpu(self, E_beams, dz_A, beam_info,
                                   periodic=False, spectral_taper=None):
        """
        Per-beam angular-spectrum propagation by ``dz_A`` Angstrom with
        per-beam carrier-wave subtraction (Eq. 11 of the dynamical-method
        plan, exact form).

        Each beam m has its own carrier wave with k-vector beam_info[m]['k_vec'].
        The propagator subtracts this carrier exactly, so the envelope phase
        evolution for the Bragg beam (g != 0) preserves the chi_h voxel maps'
        exp(-i 2 pi G_h . r) carrier across slices.  E_g then builds
        coherently over many slices.

        Args:
            E_beams: list of M CuPy arrays (NyB, NzB) complex64.
            dz_A: slice thickness in Angstrom.
            beam_info: list of M beam descriptors providing 'k_vec' (1/Angstrom,
                with 2 pi) and 'cos_theta' (legacy fallback if k_vec missing).
            periodic: treat the transverse grid as a periodic cell (no
                padding, field wraps).

        Returns:
            list of M propagated CuPy arrays.
        """
        if not hasattr(self, '_prop_kernel_cache') or self._prop_kernel_cache is None:
            self._prop_kernel_cache = self.build_propagation_multiplier_kernel()
        kernel = self._prop_kernel_cache

        # Axis convention.  The envelope arrays are shaped
        # (_beam_Ny, _beam_Nz) = (axis0 = e1/u, axis1 = e2/v).
        # _angular_spectrum_propagate_gpu does `Nz, Ny = F.shape[0],
        # F.shape[1]`, then builds ky over Ny (= axis1 = e2/v) from the `dy`
        # arg and kz over Nz (= axis0 = e1/u) from the `dz` arg; the
        # multiplier kernel pairs k_g_perp_y with ky and k_g_perp_z with kz.
        # So the e2/v quantities go in the `dy`/`k_g_perp_y` arguments and
        # the e1/u quantities in `dz`/`k_g_perp_z`.  Swapping them subtracts
        # the Bragg carrier on the wrong grid axis: E_g de-phases per slice
        # instead of building coherently, and there is no Pendellosung.
        dy_m = float(self._beam_dv) * 1e-10      # e2/v pitch -> ky / axis1
        dz_pix_m = float(self._beam_du) * 1e-10  # e1/u pitch -> kz / axis0
        dz_m = float(dz_A) * 1e-10

        # Beam-grid axes (in lab frame).  Convert k from 1/A to rad/m.
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        e1 = np.asarray(self._beam_e1, dtype=np.float64)
        e2 = np.asarray(self._beam_e2, dtype=np.float64)
        # Convert 1/A (with 2 pi) to rad/m: multiply by 1e10.
        for m in range(len(E_beams)):
            kvec_iA = np.asarray(beam_info[m].get('k_vec', None), dtype=np.float64)
            if kvec_iA is None or kvec_iA.size != 3:
                # Fallback to cos_theta legacy path
                cos_theta_m = float(beam_info[m].get("cos_theta", 1.0))
                E_beams[m] = self._angular_spectrum_propagate_gpu(
                    E_beams[m], dy_m, dz_pix_m, dz_m, kernel,
                    step_max=0.02, pad_factor=1.0, padding_mode="edge",
                    cos_theta=cos_theta_m,
                )
                continue
            # Project k_vec onto beam-grid axes (1/A with 2 pi).  The
            # carrier-subtraction kernel pairs k_g_perp_y with ky (= field
            # axis1 = e2/v) and k_g_perp_z with kz (= field axis0 = e1/u),
            # so the e2 component must go to k_g_perp_y and the e1 component
            # to k_g_perp_z (see the axis-convention note above).
            k_g_axis_iA = float(np.dot(kvec_iA, k_hat))
            k_g_perp_y_iA = float(np.dot(kvec_iA, e2))  # ky <-> e2/axis1
            k_g_perp_z_iA = float(np.dot(kvec_iA, e1))  # kz <-> e1/axis0
            # Convert to rad/m for the kernel (which expects SI units consistent
            # with dy_m, dz_pix_m, dz_m).  k [1/A with 2 pi] * 1e10 = k [rad/m].
            k_g_axis_m = k_g_axis_iA * 1e10
            k_g_perp_y_m = k_g_perp_y_iA * 1e10
            k_g_perp_z_m = k_g_perp_z_iA * 1e10
            if periodic:
                E_beams[m] = self._asp_periodic_gpu(
                    E_beams[m], dy_m, dz_pix_m, dz_m, kernel,
                    k_g_axis_m, k_g_perp_y_m, k_g_perp_z_m)
            else:
                E_beams[m] = self._angular_spectrum_propagate_gpu(
                    E_beams[m], dy_m, dz_pix_m, dz_m, kernel,
                    step_max=0.02, pad_factor=1.0, padding_mode="edge",
                    k_g_axis=k_g_axis_m,
                    k_g_perp_y=k_g_perp_y_m,
                    k_g_perp_z=k_g_perp_z_m,
                )
            if spectral_taper is not None:
                E_beams[m] = self._spectral_taper_gpu(E_beams[m], spectral_taper)
        return E_beams

    def _beam_coupling_step_gpu(self, E_beams, chi_maps_slice, k_A,
                                dz_A=None, beam_info=None):
        """
        Backward-compatibility wrapper.  Calls transmission-only by default
        (legacy semantics).  When ``dz_A`` and ``beam_info`` are both
        provided, additionally applies the per-beam ASP propagation step
        (Lie-Trotter split-step).

        Args:
            E_beams: list of M CuPy arrays (NyB, NzB) complex64.
            chi_maps_slice: dict (a,b) -> complex64 GPU array (NyB, NzB).
            k_A: transmission-step phase prefactor.
            dz_A: optional slice thickness in Angstrom for ASP propagation.
            beam_info: optional list of M beam descriptors (need cos_theta).

        Returns:
            list of M CuPy arrays.
        """
        E_beams = self._beam_transmission_step_gpu(E_beams, chi_maps_slice, k_A)
        if dz_A is not None and beam_info is not None:
            E_beams = self._beam_propagation_step_gpu(E_beams, dz_A, beam_info)
        return E_beams

    # -------------------------------------------------------------------------
    # FP32-robust atom-table builder for the dynamical multislice.  The
    # integer/fractional voxel-coordinate split uses _two_prod_fp32 and
    # _two_sum_fp32 so atoms at sample-scale (~mm) positions still get
    # sub-voxel weights at FP32 precision.
    # -------------------------------------------------------------------------
    def _sample_face_bounds(self, sample, stage, normals):
        """(lo, hi) of n . r over all atoms (lab, Angstrom) for each unit normal."""
        R = np.asarray(stage.rotation, dtype=np.float64)
        T = np.asarray(stage.translation, dtype=np.float64)
        N = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        lo = np.full(N.shape[0], np.inf)
        hi = np.full(N.shape[0], -np.inf)
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            pos = sample.load_chunk_positions(cid, use_gpu=False)
            if pos is None or pos.size == 0:
                continue
            s = (np.asarray(pos, dtype=np.float64) @ R.T + T) @ N.T
            lo = np.minimum(lo, s.min(axis=0))
            hi = np.maximum(hi, s.max(axis=0))
        return lo, hi

    def _averaged_chi(self, sample, stage, s_min_A, s_max_A, g_list, kernel_radius=0,
                      periodic=False, occupied=0.9, energy_eV=None, cache=None):
        """
        Mean chi_0, chi_g, chi_-g of the averaged crystal over the occupied
        cells (|chi_0| above ``occupied`` times its maximum) of one full-depth
        slice on the beam grid, TSC weights in float64 (a float32 accumulator
        loses ~2 % once a cell holds ~1e6 atoms).

        chi_0 from the atoms per cell and species n_s; chi_g, the occupied-cell
        mean of the deposited chi_g map, as a sum over atoms,
            chi_g = -C sum_s f_s(|g|, E) S_s(g) / N_occ,
            S_s(g) = sum_{j in s} m_j exp(-2 pi i g.r_j),
        m_j the TSC weight of atom j on the occupied cells; chi_-g with
        conj(S_s).  n_s and S_s hold for every energy; with ``cache`` (a
        pass1_cache) they are kept for the sample's thermal state, the stage
        and the beam grid, S_s per occupied-cell mask and g.  ``energy_eV``:
        another photon energy (e.g. a fluorescence line) instead of the beam's.

        Returns:
            (chi0, [(chi_g, chi_-g) per g in g_list])
        """
        E_eV = float(self._energy) if energy_eV is None else float(energy_eV)
        lam_A = (float(self._wavelength) if energy_eV is None
                 else float(self._hq * self._c / E_eV)) * 1e10
        r_e_A = 2.81794092e-5
        C = r_e_A * lam_A ** 2 / (np.pi * float(self._beam_du) * float(self._beam_dv)
                                  * max(float(s_max_A - s_min_A), 1e-30))
        db_f0 = self.parse_f0_db_all('f0_WaasKirf.dat')
        db_f1f2 = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')

        def _f(el, gmag):
            p = db_f0.get(el)
            ss = (0.5 * gmag) ** 2
            f0 = 0.0 if p is None else p[5] + sum(p[i] * np.exp(-p[6 + i] * ss) for i in range(5))
            if el not in db_f1f2:
                an = 0j
            elif energy_eV is None:
                an = complex(self.anomalous_term(E_eV, db_f1f2[el]))
            else:
                an = self._anomalous_sharp(E_eV, el, db_f1f2[el])
            return f0 + an

        key = self._chi_state_key(sample, stage, periodic)
        if not getattr(self, "_chi_store_on", True):
            cache = None
        store = cache.get("averaged_chi") if isinstance(cache, dict) else None
        if store is None or store["key"] != key:
            store = {"key": key, "counts": None, "sums": {}}
            if isinstance(cache, dict):
                cache["averaged_chi"] = store
        if store["counts"] is None:
            store["counts"] = self._species_cell_counts(sample, stage, periodic)
        labels, n_s = store["counts"]
        f_0 = np.array([_f(s, 0.0) for s in labels], dtype=np.complex128)
        c0 = -C * np.tensordot(f_0, n_s, axes=1)
        a = np.abs(c0)
        mask = a >= occupied * a.max()
        chi0 = complex(c0[mask].mean())
        gs = [np.asarray(g, dtype=np.float64).reshape(3) for g in g_list]
        if not gs:
            return chi0, []
        sums = store["sums"].setdefault((mask.shape, np.packbits(mask).tobytes()), {})
        gkeys = [tuple(g.tolist()) for g in gs]
        new = [k for k in dict.fromkeys(gkeys) if k not in sums]
        if new:
            sums.update(zip(new, self._masked_lattice_sums(sample, stage, periodic, mask,
                                                            np.array(new), labels)))
        n_occ = float(np.count_nonzero(mask))
        out = []
        for g, k in zip(gs, gkeys):
            fg = np.array([_f(s, float(np.linalg.norm(g))) for s in labels], dtype=np.complex128)
            S = sums[k]
            out.append((complex(-C * np.sum(fg * S) / n_occ),
                        complex(-C * np.sum(fg * np.conj(S)) / n_occ)))
        return chi0, out

    _CHI_STATE_ATTRS = ("enable_temp", "temp_params", "_phonon_cfg", "_thermal_expansion_enabled",
                        "_thermal_expansion_alpha", "_thermal_expansion_alpha_xyz",
                        "_thermal_expansion_T_ref", "_temp_mass_amu", "_temp_theta_E_K",
                        "_temp_theta_D_K")

    def _chi_state_key(self, sample, stage, periodic):
        """Key of the _averaged_chi store: sample object and thermal model, stage, beam grid."""
        def _b(v):
            return np.asarray(v, dtype=np.float64).tobytes()
        return (id(sample), str(getattr(sample, "directory", "")), int(sample.chunk_total or 0),
                tuple(repr(getattr(sample, a, None)) for a in self._CHI_STATE_ATTRS),
                _b(stage.rotation), _b(stage.translation), _b(self._beam_e1), _b(self._beam_e2),
                float(self._beam_du), float(self._beam_dv), int(self._beam_Ny), int(self._beam_Nz),
                float(self._beam_uc), float(self._beam_vc), bool(periodic))

    @staticmethod
    def _tsc_weight(d):
        """TSC weight of a grid node at distance d (cells)."""
        w = cp.zeros_like(d)
        m0 = d <= 0.5
        w[m0] = 0.75 - d[m0] * d[m0]
        m1 = (~m0) & (d <= 1.5)
        t = 1.5 - d[m1]
        w[m1] = 0.5 * t * t
        return w

    def _beam_grid_atoms(self, sample, stage, periodic, labels, batch_atoms=2_000_000):
        """
        Atoms on the beam grid (one full-depth slice) in batches of
        ``batch_atoms``: (lab float64 positions (n, 3), species index into
        ``labels`` (extended in place), TSC tuple (ic, jc, wu, wv) for
        _tsc_nodes).
        """
        du, dv = float(self._beam_du), float(self._beam_dv)
        R_g = cp.asarray(np.asarray(stage.rotation, dtype=np.float64))
        T_g = cp.asarray(np.asarray(stage.translation, dtype=np.float64))
        e1_g = cp.asarray(np.asarray(self._beam_e1, dtype=np.float64))
        e2_g = cp.asarray(np.asarray(self._beam_e2, dtype=np.float64))
        uc, vc = float(self._beam_uc), float(self._beam_vc)
        bs = max(1, int(batch_atoms))
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            pos = sample.load_chunk_positions(cid, use_gpu=False)
            if pos is None or pos.size == 0:
                continue
            codes, labs = sample.load_chunk_species(cid, use_gpu=False, codes=True)
            lut = np.zeros(max(len(labs), 1), dtype=np.int32)
            for i, s in enumerate(str(v) for v in labs):
                if s not in labels:
                    labels.append(s)
                lut[i] = labels.index(s)
            code = lut[np.asarray(codes).astype(np.int64)]
            for a in range(0, int(pos.shape[0]), bs):
                pos_g = cp.asarray(pos[a:a + bs], dtype=cp.float64) @ R_g.T + T_g
                iu = (pos_g @ e1_g) / du + uc
                iv = (pos_g @ e2_g) / dv + vc
                ic = cp.floor(iu + 0.5).astype(cp.int64)
                jc = cp.floor(iv + 0.5).astype(cp.int64)
                wu = [self._tsc_weight(cp.abs(iu - (ic + o))) for o in (-1, 0, 1)]
                wv = [self._tsc_weight(cp.abs(iv - (jc + o))) for o in (-1, 0, 1)]
                del iu, iv
                yield pos_g, cp.asarray(code[a:a + bs]), (ic, jc, wu, wv)
                del pos_g, ic, jc, wu, wv
            del pos, codes, code
            cp.get_default_memory_pool().free_all_blocks()

    @staticmethod
    def _tsc_nodes(tsc, periodic, NyB, NzB):
        """The 9 TSC nodes: (flat cell index, weight, in-grid mask or None when periodic); index 0 off the grid."""
        ic, jc, wu, wv = tsc
        for di, o in enumerate((-1, 0, 1)):
            ii = ic + o
            for dj, p in enumerate((-1, 0, 1)):
                jj = jc + p
                fac = wu[di] * wv[dj]
                if periodic:
                    yield cp.mod(ii, NyB) * NzB + cp.mod(jj, NzB), fac, None
                else:
                    ok = (ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB) & (fac > 0)
                    yield cp.where(ok, ii * NzB + jj, 0), fac, ok

    def _species_cell_counts(self, sample, stage, periodic, batch_atoms=2_000_000):
        """Atoms per beam-grid cell and species over the full depth (TSC, float64): (labels, (S, NyB, NzB))."""
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        labels, acc = [], []
        for pos_g, code, tsc in self._beam_grid_atoms(sample, stage, periodic, labels, batch_atoms):
            acc += [cp.zeros(NyB * NzB, dtype=cp.float64) for _ in range(len(labels) - len(acc))]
            sp = [int(s) for s in cp.asnumpy(cp.unique(code))]
            sel = [(s, None if len(sp) == 1 else cp.nonzero(code == s)[0]) for s in sp]
            for flat, fac, ok in self._tsc_nodes(tsc, periodic, NyB, NzB):
                for s, ix in sel:
                    f_, w_, k_ = (flat, fac, ok) if ix is None else (
                        flat[ix], fac[ix], None if ok is None else ok[ix])
                    if k_ is not None:
                        f_, w_ = f_[k_], w_[k_]
                    cupyx.scatter_add(acc[s], f_, w_)
            del pos_g, code, tsc, sel
        counts = (np.stack([cp.asnumpy(a).reshape(NyB, NzB) for a in acc]) if acc
                  else np.zeros((0, NyB, NzB)))
        return labels, counts

    _PHASE_CS_SRC = ("double sv, cv; sincos(6.283185307179586 * (x * gx + y * gy + z * gz), &sv, &cv); "
                     "c = cv; s = sv;")
    _phase_cs = None

    @classmethod
    def _phase_cs_kernel(cls):
        """cos and sin of 2 pi g.r, float64, broadcast over (atoms, 1) x (1, g)."""
        if cls._phase_cs is None:
            cls._phase_cs = cp.ElementwiseKernel(
                "float64 x, float64 y, float64 z, float64 gx, float64 gy, float64 gz",
                "float64 c, float64 s", cls._PHASE_CS_SRC, "mosaic_phase_cs")
        return cls._phase_cs

    def _masked_lattice_sums(self, sample, stage, periodic, mask, g_arr, labels,
                             batch_atoms=2_000_000, block_bytes=2 ** 28):
        """
        S_s(g) = sum_{j in s} m_j exp(-2 pi i g.r_j) per species of ``labels``
        and g (rows of g_arr, 1/A lab, no 2 pi), m_j the TSC weight of atom j
        on the cells of ``mask`` (NyB, NzB): (Ng, S) complex128.  cos / sin
        blocks of at most ``block_bytes``.
        """
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        G = cp.asarray(np.asarray(g_arr, dtype=np.float64).reshape(-1, 3))
        Ng = int(G.shape[0])
        maskf = cp.asarray(np.asarray(mask, dtype=np.float64).reshape(-1))
        acc = cp.zeros((Ng, len(labels)), dtype=cp.complex128)
        kern = self._phase_cs_kernel()
        labs = list(labels)
        for pos_g, code, tsc in self._beam_grid_atoms(sample, stage, periodic, labs, batch_atoms):
            if len(labs) != len(labels):
                raise ValueError(f"species {labs[len(labels):]} missing from the cell counts")
            m = cp.zeros(int(pos_g.shape[0]), dtype=cp.float64)
            for flat, fac, ok in self._tsc_nodes(tsc, periodic, NyB, NzB):
                v = fac * maskf[flat]
                m += v if ok is None else cp.where(ok, v, 0.0)
            keep = cp.nonzero(m)[0]
            if int(keep.size) < int(m.size):
                pos_g, code, m = pos_g[keep], code[keep], m[keep]
            n = int(m.size)
            if n == 0:
                continue
            sp = [int(s) for s in cp.asnumpy(cp.unique(code))]
            W = m[None, :] if len(sp) == 1 else cp.stack([cp.where(code == s, m, 0.0) for s in sp])
            x, y, z = (cp.ascontiguousarray(pos_g[:, i])[:, None] for i in range(3))
            kb = max(1, min(Ng, int(block_bytes) // (16 * n)))
            for b0 in range(0, Ng, kb):
                Gb = G[b0:b0 + kb]
                c, s = kern(x, y, z, Gb[None, :, 0], Gb[None, :, 1], Gb[None, :, 2])
                re, im = W @ c, W @ s
                for i, si in enumerate(sp):
                    acc[b0:b0 + kb, si] += re[i] - 1j * im[i]
                del c, s, re, im
            del pos_g, code, tsc, m, keep, W, x, y, z
        return cp.asnumpy(acc)

    def _deposit_cells_gpu(self, sample, stage, edges_A, periodic, weights):
        """
        TSC deposition of per-atom weights on the beam grid, per slice.

        Args:
            weights: callable (pos_lab (N, 3) float64 cupy, codes (N,) int32
                cupy, labels (list[str])) -> dict name -> (N,) cupy array
                (real or complex).

        Returns:
            dict name -> (n_slices, NyB, NzB) complex128 or float64 NumPy array.
        """
        import cupyx
        nS = int(len(edges_A) - 1)
        du, dv = float(self._beam_du), float(self._beam_dv)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        R_g = cp.asarray(np.asarray(stage.rotation, dtype=np.float64))
        T_g = cp.asarray(np.asarray(stage.translation, dtype=np.float64))
        k_hat = np.asarray(self._direction, dtype=np.float64)
        kh_g = cp.asarray(k_hat / np.linalg.norm(k_hat))
        e1_g = cp.asarray(np.asarray(self._beam_e1, dtype=np.float64))
        e2_g = cp.asarray(np.asarray(self._beam_e2, dtype=np.float64))
        edges_g = cp.asarray(np.asarray(edges_A, dtype=np.float64))
        uc, vc = float(self._beam_uc), float(self._beam_vc)
        acc = {}
        _tsc_w = self._tsc_weight

        for cid in range(1, int(sample.chunk_total or 0) + 1):
            spc = np.asarray(sample.load_chunk_species(cid, use_gpu=False))
            pos = sample.load_chunk_positions(cid, use_gpu=False)
            if pos is None or pos.size == 0:
                continue
            pos_g = cp.asarray(pos, dtype=cp.float64) @ R_g.T + T_g
            iu = (pos_g @ e1_g) / du + uc
            iv = (pos_g @ e2_g) / dv + vc
            k_idx = cp.clip(cp.searchsorted(edges_g, pos_g @ kh_g, side="right") - 1,
                            0, nS - 1).astype(cp.int64)
            labels, codes = np.unique(spc.astype(str), return_inverse=True)
            wts = weights(pos_g, cp.asarray(codes.astype(np.int32)), [str(s) for s in labels])
            ic = cp.floor(iu + 0.5).astype(cp.int64)
            jc = cp.floor(iv + 0.5).astype(cp.int64)
            wu = [_tsc_w(cp.abs(iu - (ic + o))) for o in (-1, 0, 1)]
            wv = [_tsc_w(cp.abs(iv - (jc + o))) for o in (-1, 0, 1)]
            def _parts():
                # one real part at a time, each weight dropped once split
                for nm in list(wts.keys()):
                    wc = wts.pop(nm)
                    if cp.iscomplexobj(wc):
                        yield nm + "\x00re", cp.ascontiguousarray(wc.real)
                        yield nm + "\x00im", cp.ascontiguousarray(wc.imag)
                    else:
                        yield nm, wc.astype(cp.float64)
                    del wc

            for name, w in _parts():
                if name not in acc:
                    acc[name] = cp.zeros((nS * NyB * NzB,), dtype=cp.float64)
                out = acc[name]
                for di, dxo in enumerate((-1, 0, 1)):
                    ii = ic + dxo
                    for dj, dyo in enumerate((-1, 0, 1)):
                        jj = jc + dyo
                        fac = wu[di] * wv[dj]
                        if periodic:
                            flat = (k_idx * NyB + cp.mod(ii, NyB)) * NzB + cp.mod(jj, NzB)
                            cupyx.scatter_add(out, flat, w * fac)
                        else:
                            ok = (ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB) & (fac > 0)
                            flat = ((k_idx * NyB + ii) * NzB + jj)[ok]
                            cupyx.scatter_add(out, flat, (w * fac)[ok])
                del w
            del pos_g, iu, iv, k_idx, ic, jc, wu, wv, wts
            cp.get_default_memory_pool().free_all_blocks()
        res = {}
        for name, a in acc.items():
            a = cp.asnumpy(a).reshape(nS, NyB, NzB)
            if name.endswith("\x00re"):
                base = name[:-3]
                res[base] = res.get(base, 0) + a
            elif name.endswith("\x00im"):
                base = name[:-3]
                res[base] = res.get(base, 0) + 1j * a
            else:
                res[name] = a
        return res

    def _diffuse_absorption_maps(self, sample, stage, edges_A, beam_info, periodic, spec,
                                 polarization=False):
        """
        Absorption of the coherent beams by their own first-order diffuse
        scattering (optical potential of the sub-grid disorder).

        Per cell, the atoms' deviation from the cell average scatters a power
        fraction mu dz out of every coherent beam,
            mu = n r_e^2 int dOmega P [<|f(Q)|^2> - |<f(Q)>|^2 exp(-Q^2 s^2)],
        the total cross-section of uncorrelated composition and Gaussian
        displacement disorder (s^2 per component; correlations move the
        diffuse intensity in Q but leave its integral over a Brillouin zone
        unchanged).  <.> are cell averages over species concentrations; s^2
        follows from the static Debye-Waller factor of a reference
        reflection, |sum_j exp(-2 pi i g.r_j)| / N = exp(-2 pi^2 |g|^2 s^2),
        so it holds the sub-grid displacements only (the cell-average
        displacement is a phase of the maps).  P = 1, or the azimuthal mean
        (1 + cos^2 2theta) / 2 with polarization.

        Args:
            spec: float (uniform mu, 1/A), "auto", or dict with elastic (default
                True; False: no diffuse part), incoherent (default False; adds the
                Compton losses n sum_s c_s sigma_s of _compton_sigma), g_ref (1/A,
                lab, no 2 pi; default beam 1), sigma2 (A^2, overrides the
                estimate), n_min (fraction of the fullest cell below which
                mu = 0, default 0.2).

        Returns:
            (list of n_slices (NyB, NzB) float32 mu maps in 1/A, info dict)
        """
        nS = int(len(edges_A) - 1)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        if isinstance(spec, (int, float)) and not isinstance(spec, bool):
            mu = float(spec)
            return ([np.full((NyB, NzB), mu, dtype=np.float32) for _ in range(nS)],
                    {"mode": "uniform", "mu_mean_perA": mu})
        spec = dict(spec) if isinstance(spec, dict) else {}
        elastic = bool(spec.get("elastic", True))
        incoherent = bool(spec.get("incoherent", False))
        s2_fix = spec.get("sigma2", None)
        g_ref = spec.get("g_ref", None)
        if not elastic:
            g_ref, s2_fix = None, None
        elif g_ref is None and s2_fix is None:
            if len(beam_info) < 2:
                raise ValueError("diffuse_absorption='auto' with M = 1 needs g_ref or sigma2")
            g_ref = beam_info[1]["G"]
        g_g = None if g_ref is None else cp.asarray(np.asarray(g_ref, dtype=np.float64))

        def _w(pos_g, codes, labels):
            out = {"n": cp.ones(pos_g.shape[0], dtype=cp.float64)}
            if g_g is not None:
                out["ph"] = cp.exp(-2j * np.pi * (pos_g @ g_g))
            for i, lab in enumerate(labels):
                out["n_" + lab] = (codes == i).astype(cp.float64)
            return out

        dep = self._deposit_cells_gpu(sample, stage, edges_A, periodic, _w)
        N = dep["n"]
        labels = sorted(k[2:] for k in dep if k.startswith("n_"))
        conc = np.stack([dep["n_" + s] for s in labels]) / np.maximum(N, 1e-30)[None]
        if g_g is not None:
            g_ref = np.asarray(g_ref, dtype=np.float64)
            E = np.abs(dep["ph"]) / np.maximum(N, 1e-30)
            s2 = -np.log(np.clip(E, 1e-6, 1.0)) / (2.0 * np.pi ** 2 * float(g_ref @ g_ref))
        else:
            E = np.ones_like(N)
            s2 = np.zeros_like(N)
        if s2_fix is not None:
            s2 = np.full_like(N, float(s2_fix))

        # angular integrals on a 2theta grid
        lam_A = float(self._wavelength) * 1e10
        k = 2.0 * np.pi / lam_A
        tt = np.linspace(0.0, np.pi, 1441)
        Q = 2.0 * k * np.sin(0.5 * tt)
        wq = 2.0 * np.pi * np.sin(tt) * np.gradient(tt)
        if polarization:
            wq = wq * 0.5 * (1.0 + np.cos(tt) ** 2)
        db_f0 = self.parse_f0_db_all('f0_WaasKirf.dat')
        db_f1f2 = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')
        F = []
        for s in labels:
            p = db_f0[s]
            ss = (Q / (4.0 * np.pi)) ** 2
            f0 = p[5] + sum(p[i] * np.exp(-p[6 + i] * ss) for i in range(5))
            an = complex(self.anomalous_term(self._energy, db_f1f2[s])) if s in db_f1f2 else 0j
            F.append(f0 + an)
        F = np.asarray(F)
        A = np.array([np.sum(wq * np.abs(f) ** 2) for f in F])
        s2_grid = np.linspace(0.0, 1.0, 401)
        damp = np.exp(-np.outer(s2_grid, Q * Q))                        # (n_s2, nQ)
        B = np.real(np.einsum("sq,tq,iq,q->sti", F, F.conj(), damp, wq))  # (S, S, n_s2)
        s2c = np.clip(s2, 0.0, s2_grid[-1])
        Bc = np.empty((len(labels), len(labels)) + s2.shape)
        for a_ in range(len(labels)):
            for b_ in range(len(labels)):
                Bc[a_, b_] = np.interp(s2c, s2_grid, B[a_, b_])
        J = np.einsum("s...,s->...", conc, A) - np.einsum("s...,t...,st...->...", conc, conc, Bc)
        dz = np.diff(np.asarray(edges_A, dtype=np.float64))
        vol = float(self._beam_du) * float(self._beam_dv) * dz[:, None, None]
        n_dens = N / vol
        r_e_A = 2.81794092e-5
        mu = n_dens * r_e_A ** 2 * np.maximum(J, 0.0) if elastic else np.zeros_like(n_dens)
        mu_inc = None
        if incoherent:
            # Compton losses n sum_s c_s sigma_s (free atoms, unpolarized; _compton_sigma), A^2
            sig = np.array([self._compton_sigma(s, float(self._energy)) * 1e20 for s in labels])
            mu_inc = n_dens * np.einsum("s...,s->...", conc, sig)
            mu = mu + mu_inc
        n_min = float(spec.get("n_min", 0.2))
        mu = np.where(N >= n_min * N.max(), mu, 0.0)
        occ = N >= n_min * N.max()
        info = {"mode": "auto", "g_ref": g_ref, "labels": labels,
                "sigma2_mean_A2": float(np.mean(s2[occ])) if occ.any() else 0.0,
                "E_ref_mean": float(np.mean(E[occ])) if occ.any() else 1.0,
                "mu_mean_perA": float(np.mean(mu[occ])) if occ.any() else 0.0,
                "J_mean": float(np.mean(J[occ])) if occ.any() else 0.0,
                "n_mean_perA3": float(np.mean(n_dens[occ])) if occ.any() else 0.0,
                "mu_maps": mu.astype(np.float32)}
        info["elastic"], info["incoherent"] = elastic, incoherent
        if mu_inc is not None:
            info["mu_incoherent_mean_perA"] = float(np.mean(mu_inc[occ])) if occ.any() else 0.0
        return [mu[i].astype(np.float32) for i in range(nS)], info

    def _outgoing_wave_tables(self, sample, stage, detector, beam_info, periodic,
                              s_min_A, s_max_A, kernel_radius, spec, chi_cache=None):
        """
        Launch tables of the outgoing distorted wave (OUT_WAVE kernel).

        The averaged crystal is a uniform medium chi_0 bounded by up to three
        pairs of parallel planes lo_f <= n_f . r <= hi_f (lab).  An atom's
        emission towards pixel p leaves through the face pair with the
        shortest path along the pixel direction r_p and is weighted by
            D = t exp(i kappa d),  kappa = k (sqrt(gamma^2 + chi_0) - gamma),
            t = 2 gamma / (gamma + sqrt(gamma^2 + chi_0)),
        d the depth below that exit plane and gamma = |n . r_p|: refraction
        and absorption on the way out, and the surface transmission.
        Channels whose carrier lies within the forward band of the pixel
        direction are skipped, since the outgoing wave carries their
        averaged-crystal content (exact for the coherent beams: the forward
        channel is the exit-side integrating factor of the diffracted wave).

        Kossel branch (face pair 0): the reversed wave -k r_p entering the
        exit face is the two-beam Takagi-Taupin wave
            A_0(d) e^{i K_0.r} + A_g(d) e^{i (K_0 + 2 pi g').r},  K_0 = -k r_p,
        Laue or Bragg case by the sign of (K_0 + 2 pi g').nu, nu the inward
        normal.  The atom radiates through both terms, the second with
        momentum transfer |k r_p - 2 pi g' - k_m|.  Pixels inside a beam's
        forward band get no branch (the multislice already re-diffracts the
        averaged crystal there).

        Args:
            spec (dict): faces ("auto" or list of (normal, lo_A, hi_A)),
                chi0 (complex or None: deposited mean), fresnel (bool,
                default True), forward_band (rad/A or None: pi / min pitch),
                kossel (list of g' in 1/A, lab, no 2 pi), kossel_window
                (Darwin half-widths, None = every pixel), far_field_centre
                (lab A or None: middle of the sample), energy_eV (photon
                energy of the outgoing wave, default the beam's), chi_g (list
                of (chi_g, chi_-g) per g', default deposited), pol ("sigma",
                default, or "pi": coupling times cos 2theta), kossel_ranks
                (int, default 1: the valid branch nearest each direction in
                Darwin half-widths; n > 1: the n nearest, ascending).
            chi_cache (dict or None): pass1_cache for the _averaged_chi store.

        Returns:
            dict: nf, face (3, 3) float32, pixf (Npix, 3, 7) float32,
            qfw2 (1/m^2), pixb (Npix, 18) float32 (nearest branch),
            pixb_ranks ((n, Npix, 18) float32 or None) and ``info``.
        """
        spec = dict(spec or {})
        e_ow = spec.get("energy_eV", None)
        lam_A = (float(self._wavelength) if e_ow is None
                 else float(self._hq * self._c / float(e_ow))) * 1e10
        k = 2.0 * np.pi / lam_A
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)

        faces = spec.get("faces", "auto")
        if isinstance(faces, str):
            if periodic:
                faces = [(k_hat, float(s_min_A), float(s_max_A))]
            else:
                R = np.asarray(stage.rotation, dtype=np.float64)
                normals = [R[:, i] / np.linalg.norm(R[:, i]) for i in range(3)]
                lo, hi = self._sample_face_bounds(sample, stage, normals)
                faces = [(normals[i], float(lo[i]), float(hi[i])) for i in range(3)]
        faces = [(np.asarray(n, np.float64) / np.linalg.norm(n), float(lo), float(hi))
                 for (n, lo, hi) in faces][:3]
        nf = len(faces)

        kossel = [np.asarray(g, dtype=np.float64) for g in (spec.get("kossel") or [])]
        chi0_in = spec.get("chi0", None)
        chig_in = spec.get("chi_g", None)
        if chi0_in is not None and (not kossel or chig_in is not None):
            chi0_dep, chig_list = None, (list(chig_in) if kossel else [])
        else:
            chi0_dep, chig_list = self._averaged_chi(
                sample, stage, s_min_A, s_max_A, kossel, kernel_radius, periodic,
                energy_eV=e_ow, cache=chi_cache)
            if chig_in is not None:
                chig_list = list(chig_in)
        pol_pi = str(spec.get("pol", "sigma")).lower() == "pi"
        chi0 = complex(chi0_in) if chi0_in is not None else chi0_dep + complex(spec.get("chi0_add", 0.0))
        fresnel = bool(spec.get("fresnel", True))

        mp = np.asarray(detector.pixel_coordinates, dtype=np.float64)
        centre = spec.get("far_field_centre", None)
        if centre is None:
            centre = k_hat * 0.5 * (s_min_A + s_max_A)
        rel = mp - np.asarray(centre, dtype=np.float64)[:, None]
        rp = rel / np.linalg.norm(rel, axis=0, keepdims=True)
        npix = rp.shape[1]

        face_arr = np.zeros((3, 3), dtype=np.float32)
        pixf = np.zeros((npix, 3, 7), dtype=np.float32)
        pixf[:, :, 5] = 1.0
        t_face0 = np.ones(npix, dtype=np.complex128)
        for f, (n, lo, hi) in enumerate(faces):
            face_arr[f] = n
            d = n @ rp
            sg = np.where(np.abs(d) > 1e-9, np.sign(d), 0.0)
            gam = np.abs(d)
            q = np.sqrt(gam * gam + chi0 + 0j)
            kap = k * (q - gam) * 1e10
            t = (2.0 * gam / (gam + q)) if fresnel else np.ones(npix, np.complex128)
            t = np.where(sg != 0.0, t, 1.0)
            if f == 0:
                t_face0 = t
            pixf[:, f, 0] = sg
            pixf[:, f, 1] = np.where(d > 0, hi, lo) * 1e-10
            pixf[:, f, 2] = np.where(sg != 0.0, 1.0 / np.maximum(gam, 1e-30), 0.0)
            pixf[:, f, 3] = kap.real
            pixf[:, f, 4] = kap.imag
            pixf[:, f, 5] = t.real
            pixf[:, f, 6] = t.imag

        du, dv = float(self._beam_du), float(self._beam_dv)
        qfw = spec.get("forward_band", None)
        if qfw is None:
            qfw = np.pi / max(min(du, dv), 1e-12)
        qfw = float(qfw)

        pixb = np.zeros((npix, 18), dtype=np.float32)
        pixb_r = None
        n_rank = max(1, int(spec.get("kossel_ranks", 1) or 1))
        info = {"chi0": chi0, "chi0_deposited": chi0_dep, "faces": faces,
                "forward_band_perA": qfw, "kossel": [], "n_branch": 0}
        if kossel and nf > 0:
            # pixels inside a beam's forward band keep the direct wave only
            out_band = np.ones(npix, dtype=bool)
            for bd in beam_info:
                km = np.asarray(bd["k_vec"], dtype=np.float64)
                out_band &= np.linalg.norm(k * rp - km[:, None], axis=0) > qfw
            n0, lo0, hi0 = faces[0]
            sg0 = np.sign(n0 @ rp)
            nu = -sg0[None, :] * n0[:, None]                     # inward normal
            g0 = np.abs(n0 @ rp)
            Tth = (hi0 - lo0)
            best_w = np.full(npix, np.inf)
            # within ~3 critical angles of the face the two-beam TT branch needs
            # the specular (grazing-incidence) boundary conditions: exit wave only
            gmin = max(1e-3, 3.0 * float(np.sqrt(abs(chi0))))
            info["kossel_gamma_min"] = gmin
            win = spec.get("kossel_window", None)

            def geometry(g, cg, cmg, sel):
                """K_g, gamma_h, alpha, distance in Darwin half-widths and validity on directions sel."""
                Kg = -k * rp[:, sel] + 2.0 * np.pi * g[:, None]
                gg = np.sum(Kg * nu[:, sel], axis=0) / k
                alpha = 1.0 - np.sum(Kg * Kg, axis=0) / (k * k)
                half = 2.0 * np.sqrt(abs(cg * cmg)) * np.sqrt(np.abs(gg) / np.maximum(g0[sel], 1e-12))
                w = np.abs(alpha) / np.maximum(half, 1e-30)
                # the diffracted wave must propagate well inside the crystal:
                # gg^2 >> |chi_0 + alpha| (else evanescent, grazing-incidence regime)
                ok = (out_band[sel] & (sg0[sel] != 0) & (np.abs(gg) > gmin) & (g0[sel] > gmin)
                      & (gg * gg > 9.0 * (abs(chi0) + np.abs(alpha))))
                if win is not None:
                    ok &= w < float(win)
                return Kg, gg, alpha, w, ok

            def record(g, cg, cmg, idx, Kg, ggi, al):
                """Branch rows on directions idx (Kg, gamma_h, alpha taken on idx)."""
                # diagonal: exact uncoupled refraction k (sqrt(gamma^2 + c) - gamma)
                # (k c / 2 gamma to first order), so that off the Bragg condition
                # the branch reduces to the exit wave also towards grazing
                gi = g0[idx]
                a00 = 1j * k * (np.sqrt(gi * gi + chi0 + 0j) - gi)
                a01 = 1j * k * cmg / (2.0 * gi)
                a10 = 1j * k * cg / (2.0 * ggi)
                if pol_pi:
                    c2t = (-k * np.sum(rp[:, idx] * Kg, axis=0)
                           / (k * np.linalg.norm(Kg, axis=0)))
                    a01 = a01 * c2t
                    a10 = a10 * c2t
                a11 = 1j * k * (np.sign(ggi) * np.sqrt(ggi * ggi + chi0 + al + 0j) - ggi)
                hm = 0.5 * (a00 + a11)
                disc = np.sqrt(0.25 * (a00 - a11) ** 2 + a01 * a10 + 0j)
                l1, l2 = hm + disc, hm - disc
                z1 = np.where(l1.real > 0, Tth, 0.0)
                z2 = np.where(l2.real > 0, Tth, 0.0)
                v10, v11 = a01, l1 - a00
                v20, v21 = a01, l2 - a00
                bragg = ggi < 0
                E1 = np.exp(-l1 * z1)
                E2 = np.exp(-l2 * z2)
                F1 = np.where(bragg, np.exp(l1 * (Tth - z1)), E1)
                F2 = np.where(bragg, np.exp(l2 * (Tth - z2)), E2)
                M00, M01 = v10 * E1, v20 * E2
                M10, M11 = v11 * F1, v21 * F2
                det = M00 * M11 - M01 * M10
                t0 = t_face0[idx]
                c1 = t0 * M11 / det
                c2 = -t0 * M10 / det
                rec = np.zeros((idx.size, 18), dtype=np.float64)
                rec[:, 0] = 1.0
                rec[:, 1:4] = (g * 1e10)[None, :]
                rec[:, 4], rec[:, 5] = (l1 * 1e10).real, (l1 * 1e10).imag
                rec[:, 6], rec[:, 7] = (l2 * 1e10).real, (l2 * 1e10).imag
                rec[:, 8], rec[:, 9] = z1 * 1e-10, z2 * 1e-10
                for col, val in ((10, c1 * v10), (12, c2 * v20), (14, c1 * v11), (16, c2 * v21)):
                    rec[:, col], rec[:, col + 1] = val.real, val.imag
                return rec

            if n_rank > 1:
                # the n_rank valid branches nearest each direction, ascending
                bw = np.full((n_rank, npix), np.inf)
                bi = np.full((n_rank, npix), -1, dtype=np.int64)
            for j, (g, (cg, cmg)) in enumerate(zip(kossel, chig_list)):
                info["kossel"].append({"g": g, "chi_g": cg, "chi_mg": cmg})
                if abs(cmg) < 1e-30 or abs(cg) < 1e-30:
                    continue
                Kg, gg, alpha, w, ok = geometry(g, cg, cmg, slice(None))
                if n_rank > 1:
                    cw, ci = np.where(ok, w, np.inf), np.full(npix, j, dtype=np.int64)
                    for r in range(n_rank):
                        sw = cw < bw[r]
                        bw[r], cw = np.where(sw, cw, bw[r]), np.where(sw, bw[r], cw)
                        bi[r], ci = np.where(sw, ci, bi[r]), np.where(sw, bi[r], ci)
                    continue
                ok &= w < best_w
                if not ok.any():
                    continue
                idx = np.nonzero(ok)[0]
                best_w[idx] = w[idx]
                pixb[idx] = record(g, cg, cmg, idx, Kg[:, idx], gg[idx], alpha[idx]).astype(np.float32)
            if n_rank > 1:
                pixb_r = np.zeros((n_rank, npix, 18), dtype=np.float32)
                for j, (g, (cg, cmg)) in enumerate(zip(kossel, chig_list)):
                    hit = bi == j
                    sel = np.nonzero(hit.any(axis=0))[0]
                    if sel.size == 0:
                        continue
                    Kg, gg, alpha, _, _ = geometry(g, cg, cmg, sel)
                    rec = record(g, cg, cmg, sel, Kg, gg, alpha).astype(np.float32)
                    for r in range(n_rank):
                        m = hit[r, sel]
                        pixb_r[r, sel[m]] = rec[m]
                pixb = pixb_r[0]
            info["n_branch"] = int(np.count_nonzero(pixb[:, 0]))
        info["pixf"] = pixf
        info["pixb"] = pixb
        info["r_pix"] = rp
        return {"nf": nf, "face": face_arr, "pixf": pixf,
                "qfw2": float((qfw * 1e10) ** 2), "pixb": pixb, "pixb_ranks": pixb_r, "info": info}

    def _build_atom_table_for_multislice(self, sample, stage, edges_A, n_final,
                                         only_chunks=None, keep_order=False):
        """
        Build per-chunk FP32-robust atom tables for the multislice + LS pipeline.

        Each chunk's table stays independent rather than being concatenated
        into one global buffer, so the multislice loop and the LS step iterate
        per-chunk and peak host memory is bounded by the largest single chunk
        (~30 MB for 1M atoms) rather than by the whole sample (>20 GB at a
        billion atoms, counting positions, indices, fractions, species and
        atom_M_amps).

        ``iu_int`` / ``iv_int`` are int32, not int64: voxel grids never exceed
        2^31 - 1 cells per axis.

        Args:
            sample: Chunked sample object.
            stage: Stage with rotation (3x3) and translation (3,) in Angstrom.
            edges_A: (n_final + 1,) array of slice depth edges in Angstrom.
            n_final: Number of slices.
            only_chunks: optional iterable of chunk ids to build (default:
                all).  The streaming LS pass calls this one chunk at a time.
            keep_order: also return ``order``, the indices of the table's atoms
                in the chunk as loaded.

        Returns:
            dict mapping ``cid`` (int chunk id, 1-indexed) to a per-chunk
            table dict with keys:

                all_pos    (N_chunk, 3) float32 lab-frame positions (A)
                all_spc    (N_chunk,) species labels
                iu_int     (N_chunk,) int32 voxel integer indices (sorted by slice)
                iv_int     (N_chunk,) int32 voxel integer indices (sorted by slice)
                iu_frac    (N_chunk,) float32 fractional weights in [0, 1)
                iv_frac    (N_chunk,) float32 fractional weights in [0, 1)
                slice_starts (n_final + 1,) int64 slice-boundary indices
                              into THIS chunk's sorted arrays
                N_total    int  -- atoms in this chunk

            Plus a special key ``"_meta"`` with:
                N_total_all int  -- total atoms across all chunks
                chunk_ids   list[int] -- ordered list of populated chunk ids

            Returns None if no atoms.

        With the gpu_atom_table speed-up the columns are computed on the
        current device (``_atom_table_device``), bit-identical to the host
        build; chunks that do not fit the device budget are built on the host.
        """
        NyB = int(self._beam_Ny)
        NzB = int(self._beam_Nz)
        du_A = float(self._beam_du)
        dv_A = float(self._beam_dv)
        inv_du = np.float32(1.0 / du_A)
        inv_dv = np.float32(1.0 / dv_A)
        e1 = self._beam_e1.astype(np.float32)
        e2 = self._beam_e2.astype(np.float32)
        k_hat = (self._direction / np.linalg.norm(self._direction)).astype(np.float32)
        uc = np.float32(self._beam_uc)
        vc = np.float32(self._beam_vc)
        consts = (e1, e2, inv_du, inv_dv, uc, vc, k_hat)
        edges64 = np.asarray(edges_A, dtype=np.float64)

        dev = None
        if getattr(self, "_gpu_atom_table", True) and cp is not None:
            try:
                if hardware.gpu_devices():
                    dev = {"edges": cp.asarray(np.asarray(edges_A)), "edges64": cp.asarray(edges64)}
            except Exception:
                dev = None

        per_chunk = {}
        chunk_ids = []
        N_total_all = 0

        chunk_total = int(sample.chunk_total or 0)
        if only_chunks is None:
            only_chunks = range(1, chunk_total + 1)
        for cid in only_chunks:
            spc_host = sample.load_chunk_species(cid, use_gpu=False)
            pos_host = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32)
            if pos_host.size == 0:
                continue
            pos_lab = pos_host @ stage.rotation.astype(np.float32).T
            pos_lab = pos_lab + stage.translation.astype(np.float32)

            built = self._atom_table_device(pos_lab, consts, dev, n_final) if dev is not None else None
            if built is not None:
                cols, sort_idx, counts = built
                pos_lab = cols["all_pos"]
                spc_host = np.asarray(spc_host)[sort_idx]
                iu_int, iv_int = cols["iu_int"], cols["iv_int"]
                iu_frac, iv_frac, s_frac = cols["iu_frac"], cols["iv_frac"], cols["s_frac"]
            else:
                cols = self._atom_table_columns(pos_lab, np, consts, edges_A, edges64, n_final)
                k_idx = cols["k_idx"]
                # Sort THIS chunk's atoms by slice in place; keeps slice atoms
                # contiguous so the multislice loop can do range slices directly.
                sort_idx = np.argsort(k_idx, kind='stable')
                pos_lab = pos_lab[sort_idx]
                spc_host = np.asarray(spc_host)[sort_idx]
                iu_int = cols["iu_int"][sort_idx]
                iv_int = cols["iv_int"][sort_idx]
                iu_frac = cols["iu_frac"][sort_idx]
                iv_frac = cols["iv_frac"][sort_idx]
                s_frac = cols["s_frac"][sort_idx]
                k_idx = k_idx[sort_idx]
                counts = np.bincount(k_idx, minlength=n_final)
            del cols

            # Per-chunk slice_starts indexing into THIS chunk's arrays.
            chunk_slice_starts = np.zeros(n_final + 1, dtype=np.int64)
            np.cumsum(counts, out=chunk_slice_starts[1:])

            N_chunk = int(pos_lab.shape[0])
            per_chunk[cid] = {
                "all_pos": pos_lab,
                "all_spc": spc_host,
                "iu_int": iu_int,
                "iv_int": iv_int,
                "iu_frac": iu_frac,
                "iv_frac": iv_frac,
                "s_frac": s_frac,
                "slice_starts": chunk_slice_starts,
                "N_total": N_chunk,
            }
            if keep_order:
                per_chunk[cid]["order"] = sort_idx
            chunk_ids.append(cid)
            N_total_all += N_chunk

        if not chunk_ids:
            return None
        per_chunk["_meta"] = {
            "N_total_all": int(N_total_all),
            "chunk_ids": chunk_ids,
        }
        return per_chunk

    def _atom_table_columns(self, pos_lab, xp, consts, edges, edges64, n_final):
        """
        Voxel indices and fractions, slice index and depth fraction of each
        atom, unsorted, for the host (``xp`` = numpy) and device (``xp`` =
        cupy) table builds.  Every step is one IEEE operation in the same
        order on either, so both give the same bits.

        Args:
            pos_lab: (N, 3) float32 lab-frame positions (A).
            consts: (e1, e2, inv_du, inv_dv, uc, vc, k_hat), float32.
            edges: slice edges as given (searchsorted); edges64: float64 copy.

        Returns:
            dict: iu_int, iv_int, k_idx int32; iu_frac, iv_frac, s_frac float32.
        """
        e1, e2, inv_du, inv_dv, uc, vc, k_hat = consts
        # ---- FP32-robust dot products pos_lab . e1 and pos_lab . e2 ----
        hx, lx = self._two_prod_fp32(pos_lab[:, 0], e1[0])
        hy, ly = self._two_prod_fp32(pos_lab[:, 1], e1[1])
        hz, lz = self._two_prod_fp32(pos_lab[:, 2], e1[2])
        s1, e_s1 = self._two_sum_fp32(hx, hy)
        au_high, e_s2 = self._two_sum_fp32(s1, hz)
        au_low = (e_s1 + e_s2 + lx + ly + lz).astype(np.float32)

        hx2, lx2 = self._two_prod_fp32(pos_lab[:, 0], e2[0])
        hy2, ly2 = self._two_prod_fp32(pos_lab[:, 1], e2[1])
        hz2, lz2 = self._two_prod_fp32(pos_lab[:, 2], e2[2])
        s1v, e_s1v = self._two_sum_fp32(hx2, hy2)
        av_high, e_s2v = self._two_sum_fp32(s1v, hz2)
        av_low = (e_s1v + e_s2v + lx2 + ly2 + lz2).astype(np.float32)

        # ---- FP32-robust division au / du_A and av / dv_A ----
        iu_h_high, iu_h_low = self._two_prod_fp32(au_high, inv_du)
        iu_total_low = (iu_h_low + au_low * inv_du).astype(np.float32)
        iu_h_high = (iu_h_high + uc).astype(np.float32)

        iv_h_high, iv_h_low = self._two_prod_fp32(av_high, inv_dv)
        iv_total_low = (iv_h_low + av_low * inv_dv).astype(np.float32)
        iv_h_high = (iv_h_high + vc).astype(np.float32)

        # Integer + fractional split (FP32-robust).  Indices stay int32;
        # voxel-grid sizes never need more.
        iu_int_h = xp.floor(iu_h_high).astype(np.int32)
        frac_h_u = (iu_h_high - iu_int_h.astype(np.float32)).astype(np.float32)
        iu_frac = (frac_h_u + iu_total_low).astype(np.float32)
        wrap_u = xp.floor(iu_frac).astype(np.int32)
        iu_int = (iu_int_h + wrap_u).astype(np.int32)
        iu_frac = (iu_frac - wrap_u.astype(np.float32)).astype(np.float32)

        iv_int_h = xp.floor(iv_h_high).astype(np.int32)
        frac_h_v = (iv_h_high - iv_int_h.astype(np.float32)).astype(np.float32)
        iv_frac = (frac_h_v + iv_total_low).astype(np.float32)
        wrap_v = xp.floor(iv_frac).astype(np.int32)
        iv_int = (iv_int_h + wrap_v).astype(np.int32)
        iv_frac = (iv_frac - wrap_v.astype(np.float32)).astype(np.float32)

        # Slice index along the beam direction
        s_vals = (pos_lab[:, 0] * k_hat[0]
                  + pos_lab[:, 1] * k_hat[1]
                  + pos_lab[:, 2] * k_hat[2])
        k_idx = xp.clip(
            xp.searchsorted(edges, s_vals, side="right") - 1,
            0, n_final - 1,
        ).astype(np.int32)
        # Fractional depth inside the slice, for interpolating the
        # envelope between the slice entrance and exit fields.
        e_lo = edges64[k_idx]
        e_hi = edges64[k_idx + 1]
        s_frac = xp.clip((s_vals.astype(np.float64) - e_lo)
                         / xp.maximum(e_hi - e_lo, 1e-30), 0.0, 1.0
                         ).astype(np.float32)
        return {"iu_int": iu_int, "iv_int": iv_int, "iu_frac": iu_frac,
                "iv_frac": iv_frac, "s_frac": s_frac, "k_idx": k_idx}

    def _atom_table_device(self, pos_lab, consts, dev, n_final, block=1 << 21):
        """
        One chunk's table columns on the current device, sorted by slice
        (stable, as the host build), returned as host arrays.

        Args:
            pos_lab: (N, 3) float32 lab-frame positions (A), host.
            dev: device copies of the slice edges ("edges", "edges64").
            block: atoms per column pass (bounds the temporaries, ~200 B each).

        Returns:
            tuple or None: (columns all_pos, iu_int, iv_int, iu_frac, iv_frac,
            s_frac; stable sort order; atoms per slice), or None when the
            chunk does not fit the device budget (~72 B per atom).
        """
        N = int(pos_lab.shape[0])
        blk = int(max(1, min(N, block)))
        try:
            if hardware.device_governor().allowance() < 72 * N + 200 * blk:
                return None
        except Exception:
            return None
        names = ("iu_int", "iv_int", "iu_frac", "iv_frac", "s_frac")
        try:
            pos_g = cp.asarray(pos_lab)
            out = {nm: cp.empty(N, dtype=cp.int32 if nm.endswith("_int") else cp.float32) for nm in names}
            k_g = cp.empty(N, dtype=cp.int32)
            for b0 in range(0, N, blk):
                b1 = min(N, b0 + blk)
                c = self._atom_table_columns(pos_g[b0:b1], cp, consts, dev["edges"], dev["edges64"], n_final)
                for nm in names:
                    out[nm][b0:b1] = c[nm]
                k_g[b0:b1] = c["k_idx"]
                del c
            sort_g = cp.argsort(k_g, kind="stable")
            counts = cp.asnumpy(cp.bincount(k_g, minlength=n_final))
            del k_g
            cols = {"all_pos": cp.asnumpy(pos_g[sort_g])}
            del pos_g
            for nm in names:
                cols[nm] = cp.asnumpy(out.pop(nm)[sort_g])
            sort_idx = cp.asnumpy(sort_g)
            del sort_g
        except cp.cuda.memory.OutOfMemoryError:
            pos_g = out = k_g = sort_g = c = None
            cp.get_default_memory_pool().free_all_blocks()
            self._log("verbose", f"[beam] atom table: {N} atoms did not fit the device, host build")
            return None
        return cols, sort_idx, counts

    def _run_multislice_store(
        self, chi_maps, beam_info, transmission_k_A, dz_A, n_final,
        NyB, NzB, M, thickness_A,
        apply_propagation=True,
        slice_iter_reverse=False,
        initial_envelope=None,
        obliquity=None,
        periodic=False,
        dc_phase=None,
        record=None,
        spectral_taper=None,
        host_limit_bytes=(8 << 30),
    ):
        """
        Pass 1 of the dynamical path: multislice through the chi maps, storing
        the M envelope fields at every slice boundary.

        Store layout ``(n_final + 1, M, NyB, NzB)`` complex64; boundary b is
        the plane ``edges_A[b]``.  Forward pass: boundary 0 holds the incident
        field, boundary k + 1 the field after slice k.  Reverse pass: boundary
        n_final holds ``initial_envelope``, boundary k the field after slice k
        has been traversed backwards.  Kept in RAM when it fits
        ``host_limit_bytes``, else in a NumPy memmap (.npy) in the temp
        directory: sequential slice-order writes here, chunk-local reads in
        pass 2.  Size is slices x grid, independent of the atom count.

        Per slice: Strang split P(dz/2) T(dz, chi) P(dz/2); P is the
        angular-spectrum step or, in the column approximation, the scalar
        excitation-error phase ``dc_phase`` (k_t = 0 part of the propagator).
        Second order in dz; the first-order T.P form left every sampled E_h
        with half a slice of excitation-error phase, shifting rocking curves
        by ~dc*dz/2.  Reverse pass: same product with the sign of the step
        flipped; chi maps are not conjugated (Lorentz reciprocity in absorbing
        media uses the symmetric, non-Hermitian Helmholtz operator; chi ->
        chi* is the gain-medium inverse; round-trip error 0.16 %).

        Args:
            chi_maps: dict (a, b) -> list of n_final complex64 arrays
                (NyB, NzB), born_convention chi maps.
            beam_info: list of M beam descriptors.
            transmission_k_A: transmission-step phase prefactor.
            dz_A: slice thickness (positive; sign handled internally).
            initial_envelope: optional list of M (NyB, NzB) arrays; default
                (self._beam_E0_map, 0, ...).
            record: optional diagnostics dict: appends ``depth_power`` per
                slice, ``envelopes`` per slice when ``store_all``,
                ``row_envelopes`` (one e1-row per slice) when ``store_row`` is
                an index, and sets ``exit_envelopes``.

        Returns:
            (store, path): ``store`` is the (n_final + 1, M, NyB, NzB) host
            array; ``path`` is the memmap file to delete when done, or None.
        """
        shape = (int(n_final) + 1, int(M), int(NyB), int(NzB))
        nbytes = int(np.prod(shape)) * 8
        store_path = None
        if nbytes <= int(host_limit_bytes):
            store = np.empty(shape, dtype=np.complex64)
        else:
            import tempfile
            fd, store_path = tempfile.mkstemp(prefix="mosaic_env_", suffix=".npy")
            os.close(fd)
            store = np.lib.format.open_memmap(store_path, mode="w+",
                                              dtype=np.complex64, shape=shape)
            self._log("normal",
                      f"[beam] envelope store on disk: {store_path} "
                      f"({nbytes / 1e9:.1f} GB)")

        # Initial envelope state on GPU
        if initial_envelope is None:
            E_beams_gpu = [cp.asarray(self._beam_E0_map.astype(np.complex64))]
            for _m in range(1, M):
                E_beams_gpu.append(cp.zeros((NyB, NzB), dtype=cp.complex64))
        else:
            if len(initial_envelope) != M:
                raise ValueError(
                    f"initial_envelope must have {M} entries (got "
                    f"{len(initial_envelope)})")
            E_beams_gpu = []
            for em in initial_envelope:
                if isinstance(em, cp.ndarray):
                    E_beams_gpu.append(em.astype(cp.complex64, copy=True))
                else:
                    E_beams_gpu.append(cp.asarray(em, dtype=cp.complex64))

        def _put(bnd):
            for m_idx in range(M):
                store[bnd, m_idx] = cp.asnumpy(E_beams_gpu[m_idx])

        _put(n_final if slice_iter_reverse else 0)

        propagate_ok = bool(apply_propagation) and (thickness_A > 0.0) and (dz_A > 0.0)
        prop_dz_A = -dz_A if slice_iter_reverse else dz_A
        slice_order = range(n_final - 1, -1, -1) if slice_iter_reverse else range(n_final)

        def _half_prop():
            if propagate_ok:
                self._beam_propagation_step_gpu(
                    E_beams_gpu, 0.5 * prop_dz_A, beam_info, periodic=periodic,
                    spectral_taper=spectral_taper)
            elif dc_phase is not None:
                sgn = -1.0 if slice_iter_reverse else 1.0
                for m_idx in range(M):
                    E_beams_gpu[m_idx] *= np.complex64(
                        np.exp(1j * sgn * 0.5 * float(dc_phase[m_idx])))

        for k in slice_order:
            chi_slice = {key: cp.asarray(chi_maps[key][k], dtype=cp.complex64)
                         for key in chi_maps}
            _half_prop()
            self._beam_transmission_step_gpu(
                E_beams_gpu, chi_slice, transmission_k_A, obliquity=obliquity)
            _half_prop()
            del chi_slice

            _put(k if slice_iter_reverse else k + 1)

            if record is not None:
                record.setdefault("depth_power", []).append(
                    [float(cp.sum(cp.abs(E) ** 2)) for E in E_beams_gpu])
                if record.get("store_all", False):
                    record.setdefault("envelopes", []).append(
                        [cp.asnumpy(E) for E in E_beams_gpu])
                row = record.get("store_row", None)
                if row is not None:
                    # one transverse row (axis 0 = e1/u index) per slice: the
                    # section of the field without the full 3-D record
                    record.setdefault("row_envelopes", []).append(
                        [cp.asnumpy(E[int(row)]) for E in E_beams_gpu])

        if record is not None:
            record["exit_envelopes"] = [cp.asnumpy(E) for E in E_beams_gpu]

        for _i in range(len(E_beams_gpu)):
            del E_beams_gpu[0]
        cp.get_default_memory_pool().free_all_blocks()
        if store_path is not None:
            store.flush()
        return store, store_path

    def _sample_envelopes_from_store(
        self, store, tbl, n_final, NyB, NzB, M, periodic=False, reverse=False,
    ):
        """
        Pass 2 sampler: gather the stored slice fields at one chunk's atoms.

        Bilinear in the transverse plane (FP32-robust (int, frac) voxel
        coordinates from ``_build_atom_table_for_multislice``), linear in
        depth between the slice-entrance and slice-exit boundaries at the
        atom's ``s_frac``.  Atoms outside the grid are zeroed, or wrapped when
        ``periodic``.  Runs on the current device; only the boundaries touched
        by the chunk are uploaded.

        Args:
            store: (n_final + 1, M, NyB, NzB) host array from
                ``_run_multislice_store``.
            tbl: one chunk's table (atoms sorted by slice).
            reverse: store written by a reverse pass; the entrance boundary of
                slice k is then k + 1 and the depth fraction is 1 - s_frac.

        Returns:
            (N_chunk, M) complex64 CuPy array, in the table's atom order.
        """
        N = int(tbl["N_total"])
        amps = cp.zeros((N, M), dtype=cp.complex64)
        if N == 0:
            return amps
        iu_all = cp.asarray(tbl["iu_int"])
        iv_all = cp.asarray(tbl["iv_int"])
        fu_all = cp.asarray(tbl["iu_frac"], dtype=cp.float32)
        fv_all = cp.asarray(tbl["iv_frac"], dtype=cp.float32)
        s_all = cp.asarray(tbl["s_frac"], dtype=cp.float32)
        if reverse:
            s_all = 1.0 - s_all
        starts = tbl["slice_starts"]
        if getattr(self, "_envelope_blocks", True):
            # Blocks of slices: one upload of their boundaries and one gather
            # per beam for all their atoms (same arithmetic as the per-slice
            # loop below); blocks hold <= 256 MB of boundaries.
            starts = np.asarray(starts, dtype=np.int64)
            n_fin = int(n_final)
            per_bnd = int(M) * int(NyB) * int(NzB) * 8
            blk = int(max(1, min(n_fin, (256 << 20) // max(per_bnd, 1) - 1)))
            k_atom = np.repeat(np.arange(n_fin, dtype=np.int64), np.diff(starts[:n_fin + 1]))
            NG = int(NyB) * int(NzB)
            for k0 in range(0, n_fin, blk):
                k1 = min(n_fin, k0 + blk)
                a_i, b_i = int(starts[k0]), int(starts[k1])
                if b_i <= a_i:
                    continue
                Ef = cp.asarray(store[k0:k1 + 1]).reshape(k1 + 1 - k0, int(M), NG)
                ks = cp.asarray(k_atom[a_i:b_i] - k0)
                bp, bn = (ks + 1, ks) if reverse else (ks, ks + 1)
                iu, iv = iu_all[a_i:b_i], iv_all[a_i:b_i]
                fu, fv, sf = fu_all[a_i:b_i], fv_all[a_i:b_i], s_all[a_i:b_i]
                if periodic:
                    iy0, iz0 = iu % NyB, iv % NzB
                    iy1, iz1 = (iy0 + 1) % NyB, (iz0 + 1) % NzB
                    in_grid = None
                else:
                    in_grid = ((iu >= 0) & (iu < NyB - 1) & (iv >= 0) & (iv < NzB - 1))
                    iy0, iz0 = cp.clip(iu, 0, NyB - 2), cp.clip(iv, 0, NzB - 2)
                    iy1, iz1 = iy0 + 1, iz0 + 1
                w00 = (1.0 - fu) * (1.0 - fv)
                w10 = fu * (1.0 - fv)
                w01 = (1.0 - fu) * fv
                w11 = fu * fv
                c00, c10 = iy0 * NzB + iz0, iy1 * NzB + iz0
                c01, c11 = iy0 * NzB + iz1, iy1 * NzB + iz1
                for m_idx in range(M):
                    Em = Ef[:, m_idx, :]
                    v_prev = Em[bp, c00] * w00 + Em[bp, c10] * w10 + Em[bp, c01] * w01 + Em[bp, c11] * w11
                    v_new = Em[bn, c00] * w00 + Em[bn, c10] * w10 + Em[bn, c01] * w01 + Em[bn, c11] * w11
                    v = v_prev + sf * (v_new - v_prev)
                    if in_grid is not None:
                        v = cp.where(in_grid, v, 0.0)
                    amps[a_i:b_i, m_idx] = v.astype(cp.complex64)
                del Ef, ks, bp, bn
            return amps
        for k in range(int(n_final)):
            a_i, b_i = int(starts[k]), int(starts[k + 1])
            if b_i <= a_i:
                continue
            b_prev, b_new = (k + 1, k) if reverse else (k, k + 1)
            E_prev = cp.asarray(store[b_prev])
            E_new = cp.asarray(store[b_new])
            iu = iu_all[a_i:b_i]
            iv = iv_all[a_i:b_i]
            fu = fu_all[a_i:b_i]
            fv = fv_all[a_i:b_i]
            sf = s_all[a_i:b_i]
            if periodic:
                iy0 = iu % NyB
                iz0 = iv % NzB
                iy1 = (iy0 + 1) % NyB
                iz1 = (iz0 + 1) % NzB
                in_grid = None
            else:
                in_grid = ((iu >= 0) & (iu < NyB - 1) & (iv >= 0) & (iv < NzB - 1))
                iy0 = cp.clip(iu, 0, NyB - 2)
                iz0 = cp.clip(iv, 0, NzB - 2)
                iy1 = iy0 + 1
                iz1 = iz0 + 1
            w00 = (1.0 - fu) * (1.0 - fv)
            w10 = fu * (1.0 - fv)
            w01 = (1.0 - fu) * fv
            w11 = fu * fv

            def _bilinear(E_m):
                return (E_m[iy0, iz0] * w00 + E_m[iy1, iz0] * w10
                        + E_m[iy0, iz1] * w01 + E_m[iy1, iz1] * w11)

            for m_idx in range(M):
                v_prev = _bilinear(E_prev[m_idx])
                v_new = _bilinear(E_new[m_idx])
                v = v_prev + sf * (v_new - v_prev)
                if in_grid is not None:
                    v = cp.where(in_grid, v, 0.0)
                amps[a_i:b_i, m_idx] = v.astype(cp.complex64)
            del E_prev, E_new
        return amps

    def _extend_beam_set(self, sample, stage, beam_info, s_min_A, s_max_A, periodic,
                         kernel_radius, spec):
        """
        Add the reflections of strongly scattering regions to the beam set.

        Candidates are ``spec['g_vectors']`` (1/A, lab, no 2 pi) and the most
        excited reflections of ``spec['crystals']`` (Crystal objects for the
        orientations present, e.g. twins or precipitates; _auto_select_beams).
        For each, the chi_g map is deposited over ``n_probe`` slices and the
        first-order amplitude of the g beam accumulated along every column of
        the beam grid,
            a_g = (k / 2 gamma_g) |sum_k chi_g,k exp(-i dc_g z_k) dz_k|,
        the Born parameter (pi t / Lambda_g for a region of thickness t at the
        Bragg condition).  Candidates with max a_g above ``threshold`` are
        added, strongest first, up to ``max_add``; the rest are reported.

        Args:
            spec (dict): g_vectors, crystals, n_candidates (4), n_probe (64),
                threshold (0.3), max_add (2), mode ("add" or "warn").

        Returns:
            (beam_info, info): info["candidates"] lists hkl, G, born, added;
            info["max_born_excluded"] is the validity measure of the result.
        """
        spec = dict(spec) if isinstance(spec, dict) else {}
        lam_A = float(self._wavelength) * 1e10
        kA = 2.0 * np.pi / lam_A
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        k0 = kA * k_hat
        cands = []
        for g in (spec.get("g_vectors") or []):
            cands += self._beams_from_g_vectors([g], k0, kA)[1:]
        for cr in (spec.get("crystals") or []):
            cands += self._auto_select_beams(cr, stage, M_max=1 + int(spec.get("n_candidates", 4)))[1:]
        seen = [np.asarray(b["G"], dtype=np.float64) for b in beam_info]
        uniq = []
        for c in cands:
            G = np.asarray(c["G"], dtype=np.float64)
            if any(np.linalg.norm(G - h) < 1e-6 for h in seen):
                continue
            seen.append(G)
            uniq.append(c)
        n_probe = int(spec.get("n_probe", 64))
        edges = np.linspace(s_min_A, s_max_A, n_probe + 1)
        z0, z1 = edges[:-1] - s_min_A, edges[1:] - s_min_A
        fwd = {"G": np.zeros(3, dtype=np.float64)}
        scored = []
        for c in uniq:
            maps = self._build_structure_factor_maps_gpu(
                sample, stage, edges, [fwd, c], kernel_radius, born_convention=True, periodic=periodic)
            chi_g = -np.stack([np.asarray(m, dtype=np.complex128) for m in maps[(1, 0)]])
            kv = self._consistent_carriers([beam_info[0], c])[1]["k_vec"]
            k_ax = float(kv @ k_hat)
            kt2 = float(kv @ kv) - k_ax * k_ax
            # excitation-error phase rate along the column (Laue: forward
            # root; Bragg case, k_ax < 0: backward root)
            kn = float(np.sqrt(max(kA * kA - kt2, 0.0)))
            dc_rate = (kn - k_ax) if k_ax >= 0.0 else (-kn - k_ax)
            gam = max(abs(k_ax) / kA, 0.05)
            # exact slice integral of exp(-i dc z) for chi constant in a slice
            if abs(dc_rate) * float(np.max(z1 - z0)) > 1e-6:
                w = (np.exp(-1j * dc_rate * z0) - np.exp(-1j * dc_rate * z1)) / (1j * dc_rate)
            else:
                w = (z1 - z0).astype(np.complex128)
            col = np.tensordot(w, chi_g, axes=(0, 0))
            born = float(np.abs(col).max() * kA / (2.0 * gam))
            scored.append((born, c))
        scored.sort(key=lambda t: -t[0])
        thr = float(spec.get("threshold", 0.3))
        max_add = int(spec.get("max_add", 2))
        mode = str(spec.get("mode", "add")).lower()
        out = list(beam_info)
        info = {"candidates": [], "threshold": thr}
        n_added = 0
        for born, c in scored:
            add = (born >= thr) and mode == "add" and n_added < max_add
            if add:
                out.append(dict(c))
                n_added += 1
            elif born >= thr:
                warnings.warn(f"[atomic_scattering_dynamical] reflection {c.get('hkl')} has Born "
                              f"parameter {born:.2f} >= {thr} but is not in the beam set; its "
                              f"first-order treatment is not valid")
            info["candidates"].append({"hkl": c.get("hkl"), "G": np.asarray(c["G"], dtype=np.float64),
                                       "born": born, "added": add})
        excl = [ci["born"] for ci in info["candidates"] if not ci["added"]]
        info["max_born_excluded"] = float(max(excl)) if excl else 0.0
        for bd in out:
            kv = np.asarray(bd["k_vec"], dtype=np.float64)
            kn = float(np.linalg.norm(kv))
            bd["cos_theta"] = float(np.clip(np.dot(kv / kn, k_hat), -1.0, 1.0)) if kn > 0 else 1.0
        return out, info

    # -------------------------------------------------------------------------
    # Adaptive beam sets (adaptive_beams_plan.md, phases 1 and 3): lattice
    # domains from the atoms, candidate channels on every beam's Ewald sphere,
    # a first-order screen driven by the stored pass-1 envelopes, and a closure
    # loop over pass 1.  Pass 1 stays dense (all M x M couplings).
    # -------------------------------------------------------------------------
    ADAPTIVE_DEFAULTS = {
        "tile_A": 200.0,          # tile side (grid centred on the sample's bounding box)
        "sub_A": 48.0,            # sub-box side of the lattice FFT
        "grid_A": 0.4,            # FFT grid spacing
        "n_peaks": 64,            # FFT peaks refined per sub-box
        "s_min": 0.15,            # confirmed peak: |S(g)| / S(0), f0(0)-weighted lattice sum
        "min_atoms": 200,         # sub-boxes with fewer atoms are skipped
        "b_add": 0.1,             # Born parameter at which a channel joins pass 1
        "b_abs_min": 1e-3,        # ... and its first-order amplitude, in units of the incident
        "b_screen": 0.03,         # analytic bound below which a channel is not screened
        "phi_max": 0.2,           # rad per grid cell: carrier and lattice merge tolerance
        "merge_tiles": 2,         # domains this small join a matching family within merge_loose
        "merge_loose": 5e-3,      # relative basis misfit (boundary components fitted from few atoms)
        "refine_all_atoms": True,  # family bases from all atoms of their single-family tiles
        "gamma_min": 0.05,        # |cos| to the march axis at or below which a channel is grazing
        "max_beams": 8,
        "max_iter": 4,
        "F_min": 1e-3,            # |F_G / F_0| floor of a candidate
        "domains": "auto",        # or a list of Crystal objects (no discovery)
        "fam_max_atoms": 200_000,  # atoms per family for the F_G lattice sums
    }

    def _array_module(self):
        """CuPy when a CUDA device is usable, else NumPy."""
        xp = getattr(self, "_xp_mod", None)
        if xp is None:
            xp = np
            if cp is not None:
                try:
                    if int(cp.cuda.runtime.getDeviceCount()) > 0:
                        xp = cp
                except Exception:
                    xp = np
            self._xp_mod = xp
        return xp

    @staticmethod
    def _xp_scatter_add(xp, out, idx, val):
        if xp is np:
            np.add.at(out, idx, val)
        else:
            cupyx.scatter_add(out, idx, val)

    @staticmethod
    def _to_host(a):
        return a if isinstance(a, np.ndarray) else (a.get() if hasattr(a, "get") else np.asarray(a))

    def _f_complex(self, el, g_mag):
        """f0(s = |g| / 2) + f' - i f'' of one element (chi-map convention); 0 when unknown."""
        tabs = getattr(self, "_fc_tabs", None)
        if tabs is None:
            f0db = self.parse_f0_db_all('f0_WaasKirf.dat')
            tabs = (f0db, self.parse_f1f2_db_all('f1f2_CromerLiberman.dat'), self._build_f0_zero_dict(f0db))
            self._fc_tabs = tabs
        f0db, f12db, f0z = tabs
        p = f0db.get(el)
        if p is None:
            return 0j
        if g_mag < 1e-10:
            f0 = float(f0z.get(el, 0.0))
        else:
            ss = (0.5 * float(g_mag)) ** 2
            f0 = float(p[5]) + sum(float(p[i]) * math.exp(-float(p[6 + i]) * ss) for i in range(5))
        t = f12db.get(el)
        if t is None:
            return complex(f0, 0.0)
        c = self.get_f1f2_from_params(self._energy, t)
        return complex(f0 + float(c.real), -float(c.imag))

    def _tile_atoms(self, sample, stage, tile_A, sub_A):
        """
        Tiles of side tile_A on a lab grid centred on the sample's bounding box,
        and the atoms of each tile's sub-box: the cube of side sub_A around the
        tile's atom centroid, moved inside the tile.  Three passes over the
        chunks (bounds; counts and centroids; sub-boxes).

        Returns dict: key (n, 3) tile indices, origin (3,), tile_A, side, count
        (n,), centroid (n, 3), lo (n, 3) sub-box corners, pos list of (m, 3)
        float64 lab positions, spc list of (m,) str; None without atoms.
        """
        R = np.asarray(stage.rotation, np.float64)
        T = np.asarray(stage.translation, np.float64)
        L = float(tile_A)
        s = float(min(sub_A, tile_A))
        nch = int(sample.chunk_total or 0)

        def chunks():
            for cid in range(1, nch + 1):
                pos = sample.load_chunk_positions(cid, use_gpu=False)
                if pos is None or len(pos) == 0:
                    continue
                yield cid, np.asarray(pos, np.float64) @ R.T + T

        lo_b, hi_b = np.full(3, np.inf), np.full(3, -np.inf)
        for _, p in chunks():
            lo_b, hi_b = np.minimum(lo_b, p.min(0)), np.maximum(hi_b, p.max(0))
        if not np.all(np.isfinite(lo_b)):
            return None
        n_t = np.maximum(1, np.ceil((hi_b - lo_b) / L - 1e-9).astype(np.int64))
        origin = 0.5 * (lo_b + hi_b) - 0.5 * n_t * L
        strides = np.array([n_t[1] * n_t[2], n_t[2], 1], np.int64)

        def code_of(p):
            return np.clip(np.floor((p - origin) / L).astype(np.int64), 0, n_t - 1) @ strides

        cnt, acc = {}, {}
        for _, p in chunks():
            u, inv = np.unique(code_of(p), return_inverse=True)
            inv = inv.ravel()
            c = np.bincount(inv, minlength=u.size)
            sx = np.stack([np.bincount(inv, weights=p[:, i], minlength=u.size) for i in range(3)], 1)
            for j, kk in enumerate(u.tolist()):
                cnt[kk] = cnt.get(kk, 0) + int(c[j])
                acc[kk] = acc.get(kk, 0.0) + sx[j]
        codes = np.array(sorted(cnt), dtype=np.int64)
        key = np.stack([codes // strides[0], (codes // strides[1]) % n_t[1], codes % n_t[2]], 1)
        count = np.array([cnt[c] for c in codes.tolist()], np.int64)
        cen = np.array([acc[c] for c in codes.tolist()], np.float64) / count[:, None]
        t_lo = origin + key * L
        lo = np.clip(cen - 0.5 * s, t_lo, t_lo + L - s)
        pos_l = [[] for _ in range(codes.size)]
        spc_l = [[] for _ in range(codes.size)]
        for cid, p in chunks():
            idx = np.searchsorted(codes, code_of(p))
            q = p - lo[idx]
            ii = np.flatnonzero(np.all((q >= 0.0) & (q < s), axis=1))
            if ii.size == 0:
                continue
            spc = np.asarray(sample.load_chunk_species(cid, use_gpu=False)).astype(str)
            ii = ii[np.argsort(idx[ii], kind="stable")]
            t_ids, starts = np.unique(idx[ii], return_index=True)
            ends = np.append(starts[1:], ii.size)
            for t, a, b in zip(t_ids.tolist(), starts.tolist(), ends.tolist()):
                pos_l[t].append(p[ii[a:b]])
                spc_l[t].append(spc[ii[a:b]])
        return {"key": key, "origin": origin, "tile_A": L, "side": s, "count": count, "centroid": cen,
                "lo": lo, "n_t": n_t, "strides": strides, "codes": codes,
                "pos": [np.concatenate(v) if v else np.zeros((0, 3)) for v in pos_l],
                "spc": [np.concatenate(v) if v else np.zeros(0, dtype=str) for v in spc_l]}

    @staticmethod
    def _refine_lattice_peaks(Xc, W, G0, max_step, xp, n_iter=4, batch=64):
        """
        Newton steps to the maximum of |S(g)|^2, S(g) = sum_j W_j exp(-2 pi i
        g.x_j), from each row of G0 (1/A).  Where the Hessian is not negative
        definite the step is max_step / 2 along the gradient; components are
        clipped to max_step.

        Returns (G (n, 3) float64, |S(G)| / sum W (n,)).
        """
        X = xp.asarray(np.asarray(Xc, np.float64))
        Wg = xp.asarray(np.asarray(W, np.float64))
        W0 = float(np.sum(W))
        G = np.array(G0, dtype=np.float64).reshape(-1, 3)
        two_pi = 2.0 * np.pi
        pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        XX = [X[:, i] * X[:, j] for i, j in pairs]
        h = beam._to_host

        def sums(Gb, second=True):
            w = Wg[:, None] * xp.exp(-1j * two_pi * (X @ xp.asarray(Gb.T)))
            S0 = h(w.sum(axis=0))
            if not second:
                return S0, None, None
            return S0, h(X.T @ w), h(xp.stack([xx @ w for xx in XX]))

        for _ in range(int(n_iter)):
            for b0 in range(0, G.shape[0], batch):
                Gb = G[b0:b0 + batch]
                S0, S1, S2 = sums(Gb)
                grad = 4.0 * np.pi * np.imag(np.conj(S0)[None, :] * S1)             # (3, K)
                full = np.empty((3, 3, Gb.shape[0]), dtype=np.complex128)
                for q, (i, j) in enumerate(pairs):
                    full[i, j] = S2[q]
                    full[j, i] = S2[q]
                Hm = np.moveaxis(8.0 * np.pi ** 2 * np.real(S1[:, None, :] * np.conj(S1)[None, :, :]
                                                            - np.conj(S0)[None, None, :] * full), 2, 0)
                negdef = np.linalg.eigvalsh(Hm).max(axis=1) < 0.0
                step = np.zeros_like(Gb)
                if negdef.any():
                    step[negdef] = -np.linalg.solve(Hm[negdef], grad.T[negdef][..., None])[..., 0]
                gn = np.linalg.norm(grad.T, axis=1)
                up = (~negdef) & (gn > 0)
                step[up] = 0.5 * max_step * grad.T[up] / gn[up, None]
                G[b0:b0 + batch] = Gb + np.clip(step, -max_step, max_step)
        S = np.concatenate([np.abs(sums(G[b0:b0 + batch], second=False)[0])
                            for b0 in range(0, G.shape[0], batch)]) if G.shape[0] else np.zeros(0)
        return G, S / max(W0, 1e-300)

    @staticmethod
    def _hnf_basis(Hint):
        """Basis rows (3, 3) of the integer row lattice spanned by Hint (n, 3); None below rank 3."""
        rows = [[int(v) for v in r] for r in np.asarray(Hint, dtype=np.int64)]
        rows = [r for r in rows if any(r)]
        basis = []
        for col in range(3):
            while True:
                nz = [r for r in rows if r[col] != 0]
                if len(nz) <= 1:
                    break
                piv = min(nz, key=lambda r: abs(r[col]))
                new = [piv]
                for r in rows:
                    if r is piv:
                        continue
                    if r[col] != 0:
                        q = r[col] // piv[col]
                        r = [a - q * b for a, b in zip(r, piv)]
                    if any(r):
                        new.append(r)
                rows = new
            nz = [r for r in rows if r[col] != 0]
            if not nz:
                return None
            basis.append(nz[0])
            rows = [r for r in rows if r is not nz[0]]
        return np.array(basis, dtype=np.int64)

    @staticmethod
    def _lll_reduce(B, delta=0.75):
        """LLL-reduced, right-handed basis rows of the lattice spanned by the rows of B (3, 3)."""
        B = np.array(B, dtype=np.float64)

        def gso(B):
            Bs, mu = B.copy(), np.zeros((3, 3))
            for i in range(3):
                for j in range(i):
                    mu[i, j] = (B[i] @ Bs[j]) / (Bs[j] @ Bs[j])
                    Bs[i] = Bs[i] - mu[i, j] * Bs[j]
            return Bs, mu

        Bs, mu = gso(B)
        k, it = 1, 0
        while k < 3 and it < 500:
            it += 1
            for j in range(k - 1, -1, -1):
                q = round(mu[k, j])
                if q:
                    B[k] -= q * B[j]
                    Bs, mu = gso(B)
            if Bs[k] @ Bs[k] >= (delta - mu[k, k - 1] ** 2) * (Bs[k - 1] @ Bs[k - 1]):
                k += 1
            else:
                B[[k, k - 1]] = B[[k - 1, k]]
                Bs, mu = gso(B)
                k = max(k - 1, 1)
        if np.linalg.det(B) < 0.0:
            B[2] = -B[2]
        return B

    @staticmethod
    def _lattice_match(Bu, Bv, tol_int=0.1):
        """(C, misfit) with C integer unimodular, Bu ~ C Bv, misfit |Bu - C Bv| / |Bu|; None otherwise."""
        try:
            C = Bu @ np.linalg.inv(Bv)
        except np.linalg.LinAlgError:
            return None
        Ci = np.round(C)
        if np.max(np.abs(C - Ci)) > tol_int or abs(abs(np.linalg.det(Ci)) - 1.0) > 1e-6:
            return None
        return Ci, float(np.linalg.norm(Bu - Ci @ Bv) / np.linalg.norm(Bu))

    @classmethod
    def _lattices_from_peaks(cls, G, S, tol=0.05, tol_frac=0.03, min_inliers=6, max_lattices=3,
                             n_top=12):
        """
        Lattices that index a set of peak vectors (one half-space, 1/A).

        A basis from the triple of the n_top strongest unused peaks whose
        lattice scores highest: summed strength of the peaks it indexes (all
        coordinates within tol of integers) times its occupancy, the fraction
        of its points with |G| up to the median indexed |G| that hold a peak.
        Occupancy keeps a Sigma-3 twin boundary from being indexed by the
        common finer lattice of matrix and twin.  Extended to a finer lattice
        when at least 3 more peaks sit within tol_frac of k / d (d <= 4), the
        Hermite basis of the generators indexes them and the score rises;
        LLL-reduced and refined by least squares on the indexed peaks.
        Repeated on the peaks left (twins, boundaries), max_lattices times.

        Returns list of (B (3, 3) rows, indices of the indexed peaks).
        """
        G = np.asarray(G, np.float64).reshape(-1, 3)
        S = np.asarray(S, np.float64).reshape(-1)

        def indexed(B):
            C = G @ np.linalg.inv(B)
            return C, np.max(np.abs(C - np.round(C)), axis=1) < tol

        def score(B, ok):
            if not ok.any():
                return 0.0
            gc = float(np.median(np.linalg.norm(G[ok], axis=1))) * (1.0 + 1e-9)
            hm = np.ceil(gc * np.linalg.norm(np.linalg.inv(B).T, axis=1)).astype(np.int64)
            if np.prod(2 * hm + 1) > 200_000:
                return 0.0
            Hl = np.stack(np.meshgrid(*[np.arange(-h, h + 1) for h in hm], indexing="ij"), -1).reshape(-1, 3)
            Gl = Hl @ B
            gl = np.linalg.norm(Gl, axis=1)
            n_pts = 0.5 * int(np.sum((gl > 1e-9) & (gl <= gc)))
            n_in = int(np.sum(np.linalg.norm(G[ok], axis=1) <= gc))
            return float(S[ok].sum()) * min(1.0, n_in / max(n_pts, 1.0))

        free = np.ones(G.shape[0], dtype=bool)
        out = []
        for _ in range(int(max_lattices)):
            pool = np.flatnonzero(free)
            if pool.size < 3:
                break
            pool = pool[np.argsort(-S[pool])][:int(n_top)]
            best = None
            for a, b, c in itertools.combinations(pool.tolist(), 3):
                B = G[[a, b, c]]
                det = abs(float(np.linalg.det(B)))
                if det < 0.05 * float(np.prod(np.linalg.norm(B, axis=1))):
                    continue
                _, ok = indexed(B)
                key = (score(B, ok), -det)
                if best is None or key > best[0]:
                    best = (key, B)
            if best is None:
                break
            B = best[1]
            C, ok = indexed(B)
            gens = [np.eye(3, dtype=np.int64) * 12]
            for d in (2, 3, 4):
                fr = (~ok) & (np.max(np.abs(C * d - np.round(C * d)), axis=1) < tol_frac * d)
                if fr.any():
                    gens.append(np.round(C[fr] * 12.0).astype(np.int64))
            if len(gens) > 1:
                Hb = cls._hnf_basis(np.concatenate(gens))
                if Hb is not None:
                    B2 = (Hb / 12.0) @ B
                    _, ok2 = indexed(B2)
                    if int((ok2 & ~ok).sum()) >= 3 and score(B2, ok2) > score(B, ok):
                        B, ok = B2, ok2
            B = cls._lll_reduce(B)
            C, ok = indexed(B)
            if int(ok.sum()) < int(min_inliers):
                break
            Hk = np.round(C[ok])
            sw = np.sqrt(S[ok])[:, None]
            B = np.linalg.lstsq(Hk * sw, G[ok] * sw, rcond=None)[0]
            _, ok = indexed(B)
            out.append((B, np.flatnonzero(ok)))
            free &= ~ok
        # a lattice whose points all belong to another one found here (fundamental
        # lattice of an ordered superlattice) adds nothing: keep the finer one
        keep = []
        for i, (Bi, _) in enumerate(out):
            sub = False
            for j, (Bj, _) in enumerate(out):
                if i != j and abs(np.linalg.det(Bj)) < abs(np.linalg.det(Bi)) * (1.0 - 1e-6):
                    Cij = Bi @ np.linalg.inv(Bj)
                    sub = sub or bool(np.max(np.abs(Cij - np.round(Cij))) < tol)
            if not sub:
                keep.append(i)
        return [out[i] for i in keep]

    def _subbox_lattices(self, P, W, lo, side, g_min, sp, xp):
        """
        Lattices of the atoms of one sub-box.

        CIC deposit of the weights W (f0(0)) on a grid of ~grid_A; local maxima
        of |FFT| with |g| >= g_min and |g_i| <= 0.45 / h_i, at least 0.1 of the
        largest, in one half-space; the n_peaks strongest are refined to the
        maximum of the exact weighted lattice sum (parabolic start on log|F|,
        Newton) and kept when |S| / S(0) >= max(s_min, 4 / sqrt(n_eff)).

        Returns (lattices of _lattices_from_peaks, confirmed G (n, 3), S (n,)).
        """
        none = ([], np.zeros((0, 3)), np.zeros(0))
        m = int(P.shape[0])
        side3 = np.full(3, float(side))
        n = np.maximum(16, np.ceil(side3 / float(sp["grid_A"])).astype(np.int64))
        n += n % 2
        hh = side3 / n
        X = xp.asarray((P - lo) / hh)
        Wg = xp.asarray(np.asarray(W, np.float64))
        i0 = xp.floor(X).astype(xp.int64)
        fr = X - i0
        rho = xp.zeros(int(np.prod(n)), dtype=xp.float64)
        for o in itertools.product((0, 1), repeat=3):
            w = Wg.copy()
            flat = xp.zeros(m, dtype=xp.int64)
            for a in range(3):
                w = w * (fr[:, a] if o[a] else 1.0 - fr[:, a])
                flat = flat * int(n[a]) + (i0[:, a] + o[a]) % int(n[a])
            self._xp_scatter_add(xp, rho, flat, w)
        F = xp.abs(xp.fft.fftn(rho.reshape(tuple(int(v) for v in n))))
        del rho, X, i0, fr
        freq = [xp.fft.fftfreq(int(n[a]), d=float(hh[a])) for a in range(3)]
        GX, GY, GZ = xp.meshgrid(*freq, indexing="ij")
        valid = ((GX * GX + GY * GY + GZ * GZ >= g_min * g_min) & (xp.abs(GX) <= 0.45 / hh[0])
                 & (xp.abs(GY) <= 0.45 / hh[1]) & (xp.abs(GZ) <= 0.45 / hh[2]))
        half = (GX > 0) | ((GX == 0) & (GY > 0)) | ((GX == 0) & (GY == 0) & (GZ > 0))
        Fv = xp.where(valid, F, 0.0)
        Fmax = float(Fv.max())
        if not Fmax > 0.0:
            return none
        cand = xp.flatnonzero((half & (Fv >= 0.1 * Fmax)).ravel())
        del GX, GY, GZ, valid, half, Fv
        nn = xp.asarray(n)
        ijk = xp.stack(xp.unravel_index(cand, F.shape), 1)
        Fc = F.ravel()[cand]
        ok = xp.ones(int(cand.size), dtype=bool)
        for d in itertools.product((-1, 0, 1), repeat=3):
            if d != (0, 0, 0):
                q = (ijk + xp.asarray(d)) % nn
                ok &= Fc >= F[q[:, 0], q[:, 1], q[:, 2]]
        ijk, Fc = ijk[ok], Fc[ok]
        ijk = ijk[xp.argsort(-Fc)[:int(sp["n_peaks"])]]
        if int(ijk.shape[0]) == 0:
            return none
        G0 = xp.zeros((int(ijk.shape[0]), 3), dtype=xp.float64)
        l0 = xp.log(F[ijk[:, 0], ijk[:, 1], ijk[:, 2]] + 1e-300)
        for a in range(3):
            e = xp.asarray([1 if i == a else 0 for i in range(3)])
            qm, qp = (ijk - e) % nn, (ijk + e) % nn
            lm = xp.log(F[qm[:, 0], qm[:, 1], qm[:, 2]] + 1e-300)
            lp = xp.log(F[qp[:, 0], qp[:, 1], qp[:, 2]] + 1e-300)
            den = lm - 2.0 * l0 + lp
            dlt = xp.where(den < 0.0, 0.5 * (lm - lp) / xp.where(den < 0.0, den, -1.0), 0.0)
            G0[:, a] = freq[a][ijk[:, a]] + xp.clip(dlt, -0.5, 0.5) / float(n[a] * hh[a])
        del F
        G, S = self._refine_lattice_peaks(P - P.mean(axis=0), W, self._to_host(G0), 0.25 / float(side), xp)
        Wn = np.asarray(W, np.float64)
        n_eff = float(Wn.sum()) ** 2 / max(float((Wn * Wn).sum()), 1e-300)
        keep = S >= max(float(sp["s_min"]), 4.0 / math.sqrt(max(n_eff, 1.0)))
        G, S = G[keep], S[keep]
        return self._lattices_from_peaks(G, S), G, S

    def _discover_domains(self, sample, stage, sp):
        """
        Lattice domains of the sample (adaptive_beams_plan.md 3.1).

        Per tile, the sub-box lattices (_subbox_lattices).  Components of
        neighbouring tiles (26-neighbourhood) are one domain when their bases
        map onto each other by a unimodular integer matrix with relative misfit
        <= tol_rel; domains whose lattices match anywhere in the sample form a
        family (one reflection set).  Bases are atom-weighted means, LLL-reduced.
        tol_rel = max(3e-4, phi_max / (2 pi pitch g_max)), g_max = 2 / lambda:
        within a domain no reachable G moves by more than phi_max per grid cell.

        Returns dict: tiles (key, origin, tile_A, count, comps [(domain,
        family), ...] per tile, n_confirmed), domains, families (B, domains,
        chi0, extent_A, pos, spc for the F_G sums), tol_rel, t_s.
        """
        t0 = time.time()
        xp = self._array_module()
        lam_A = float(self._wavelength) * 1e10
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        pitch = float(max(float(getattr(self, "_beam_du", 0.0) or 0.0),
                          float(getattr(self, "_beam_dv", 0.0) or 0.0), 1.0))
        tol_rel = max(3e-4, float(sp["phi_max"]) / (2.0 * np.pi * pitch * 2.0 / lam_A))
        ta = self._tile_atoms(sample, stage, sp["tile_A"], sp["sub_A"])
        if ta is None:
            return {"tiles": None, "domains": [], "families": [], "tol_rel": tol_rel, "t_s": 0.0}
        nt = int(ta["key"].shape[0])
        d_nn = self._estimate_nearest_neighbor_distance(sample) or 2.5
        g_min = 0.25 / float(d_nn)
        f0z = self._build_f0_zero_dict(self.parse_f0_db_all('f0_WaasKirf.dat'))
        comps, n_conf, dens = [], np.zeros(nt, np.int64), np.zeros(nt)
        for t in range(nt):
            P = ta["pos"][t]
            if P.shape[0] < int(sp["min_atoms"]):
                continue
            labs, inv = np.unique(ta["spc"][t], return_inverse=True)
            W = np.array([float(f0z.get(str(el), 1.0)) for el in labs])[inv.ravel()]
            lats, Gc, Sc = self._subbox_lattices(P, W, ta["lo"][t], ta["side"], g_min, sp, xp)
            n_conf[t] = int(Sc.size)
            dens[t] = P.shape[0] / max(float(np.prod(np.maximum(np.ptp(P, axis=0), 1.0))), 1.0)
            for B, idx in lats:
                comps.append({"tile": t, "B": B, "w": float(P.shape[0]), "S": float(np.mean(Sc[idx])),
                              "n_idx": int(idx.size)})

        def union_find(n, pairs):
            par = list(range(n))

            def find(i):
                while par[i] != i:
                    par[i] = par[par[i]]
                    i = par[i]
                return i
            for i, j in pairs:
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[max(ri, rj)] = min(ri, rj)
            groups = {}
            for i in range(n):
                groups.setdefault(find(i), []).append(i)
            return list(groups.values())

        def mean_basis(members):
            ref = max(members, key=lambda x: x[1])[0]
            acc, ws = np.zeros((3, 3)), 0.0
            for B, w in members:
                mt = self._lattice_match(B, ref, tol_int=0.25)
                if mt is not None:
                    acc += w * (np.linalg.inv(mt[0]) @ B)
                    ws += w
            return self._lll_reduce(acc / ws if ws > 0 else ref)

        by_tile = {}
        for ci, c in enumerate(comps):
            by_tile.setdefault(c["tile"], []).append(ci)
        kmap = {tuple(int(v) for v in ta["key"][t]): t for t in range(nt)}
        offs = [d for d in itertools.product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]
        pairs = []
        for ci, c in enumerate(comps):
            kt = ta["key"][c["tile"]]
            for d in offs:
                t2 = kmap.get((int(kt[0]) + d[0], int(kt[1]) + d[1], int(kt[2]) + d[2]))
                for cj in by_tile.get(t2, ()) if t2 is not None else ():
                    if cj > ci:
                        mt = self._lattice_match(c["B"], comps[cj]["B"])
                        if mt is not None and mt[1] <= tol_rel:
                            pairs.append((ci, cj))
        L = float(ta["tile_A"])
        centre = ta["origin"] + (ta["key"] + 0.5) * L
        domains = []
        for g in union_find(len(comps), pairs):
            tiles = sorted({comps[i]["tile"] for i in g})
            s = centre[tiles] @ k_hat
            domains.append({"B": mean_basis([(comps[i]["B"], comps[i]["w"]) for i in g]),
                            "comps": g, "tiles": tiles, "w": float(sum(comps[i]["w"] for i in g)),
                            "n_atoms": int(sum(ta["count"][t] for t in tiles)),
                            "extent_A": float(s.max() - s.min() + L),
                            "S_mean": float(np.mean([comps[i]["S"] for i in g]))})
        def same_family(i, j):
            # a domain of at most merge_tiles tiles (a minority component of
            # boundary tiles, fitted from few atoms) joins a matching family
            # within merge_loose, also when it saw only a sublattice of it;
            # larger domains within tol_rel
            Bi, Bj = domains[i]["B"], domains[j]["B"]
            small_i = len(domains[i]["tiles"]) <= int(sp["merge_tiles"])
            small_j = len(domains[j]["tiles"]) <= int(sp["merge_tiles"])
            loose = max(tol_rel, float(sp["merge_loose"]))
            mt = self._lattice_match(Bi, Bj, tol_int=0.25)
            if mt is not None:
                return mt[1] <= (loose if (small_i or small_j) else tol_rel)
            for Ba, Bb, small in ((Bi, Bj, small_i), (Bj, Bi, small_j)):
                if small:
                    C = Ba @ np.linalg.inv(Bb)
                    Ci = np.round(C)
                    if (np.max(np.abs(C - Ci)) < 0.1 and abs(np.linalg.det(Ci)) > 1.5
                            and np.linalg.norm(Ba - Ci @ Bb) / np.linalg.norm(Ba) <= loose):
                        return True
            return False

        fam_pairs = [(i, j) for i in range(len(domains)) for j in range(i + 1, len(domains)) if same_family(i, j)]
        families = []
        for fi, g in enumerate(union_find(len(domains), fam_pairs)):
            for di in g:
                domains[di]["family"] = fi
            tiles = sorted({t for di in g for t in domains[di]["tiles"]})
            s = centre[tiles] @ k_hat
            # the basis averages the members within tol_rel of the heaviest; members
            # merged under merge_loose join the family but do not pull its lattice
            ref = domains[max(g, key=lambda di: domains[di]["w"])]["B"]
            tight = [di for di in g if (lambda mt: mt is not None and mt[1] <= tol_rel)(
                self._lattice_match(domains[di]["B"], ref, tol_int=0.25))]
            families.append({"B": mean_basis([(domains[di]["B"], domains[di]["w"]) for di in tight]),
                             "domains": g, "tiles": tiles, "extent_A": float(s.max() - s.min() + L),
                             "source": "atoms"})
        comp_dom = {}
        for di, d in enumerate(domains):
            for ci in d["comps"]:
                comp_dom[ci] = (di, d["family"])
        tile_comps = [[comp_dom[ci] for ci in by_tile.get(t, [])] for t in range(nt)]
        r_e_A = 2.81794092e-5
        rng = np.random.default_rng(0)
        for fi, fam in enumerate(families):
            pure = [t for t in fam["tiles"] if tile_comps[t] and all(f == fi for _, f in tile_comps[t])]
            use = list(pure or fam["tiles"])
            rng.shuffle(use)
            P, Sp, n_tot = [], [], 0
            for t in use:
                if n_tot >= int(sp["fam_max_atoms"]):
                    break
                P.append(ta["pos"][t])
                Sp.append(ta["spc"][t])
                n_tot += ta["pos"][t].shape[0]
            P = np.concatenate(P) if P else np.zeros((0, 3))
            fam["centre"] = P.mean(axis=0) if P.size else np.zeros(3)
            fam["pos"] = P - fam["centre"]
            fam["spc"] = np.concatenate(Sp) if Sp else np.zeros(0, dtype=str)
            labs, cnts = np.unique(fam["spc"], return_counts=True)
            f_mean = (sum(abs(self._f_complex(str(el), 0.0)) * c for el, c in zip(labs, cnts))
                      / max(int(cnts.sum()), 1)) if labs.size else 0.0
            n_med = float(np.median(dens[use])) if len(use) else 0.0
            fam["chi0"] = r_e_A * lam_A ** 2 / np.pi * n_med * f_mean
            fam["B_tiles"] = fam["B"]
            fam["B"], fam["refine"] = self._refine_family_basis(fam["B"], fam["pos"], fam["spc"], f0z, xp)
        if sp.get("refine_all_atoms", True):
            self._refine_families_all_atoms(sample, stage, ta, families, tile_comps, f0z, xp)
        out_tiles = dict(ta)
        out_tiles.pop("pos")
        out_tiles.pop("spc")
        out_tiles.update({"comps": tile_comps, "n_confirmed": n_conf})
        res = {"tiles": out_tiles, "domains": domains, "families": families, "tol_rel": tol_rel,
               "t_s": time.time() - t0, "n_tiles_lattice": int(sum(1 for c in tile_comps if c)),
               "n_tiles_searched": int(sum(1 for t in range(nt) if ta["pos"][t].shape[0] >= int(sp["min_atoms"])))}
        self._log("normal", f"[beam] domain discovery: {nt} tiles, {res['n_tiles_lattice']} indexed, "
                            f"{len(domains)} domain(s) in {len(families)} lattice famil"
                            f"{'y' if len(families) == 1 else 'ies'}, {res['t_s']:.1f} s")
        return res

    def _refine_families_all_atoms(self, sample, stage, ta, families, tile_comps, f0z, xp, n_iter=2):
        """
        Family bases refined on all atoms of their single-family tiles: Newton
        steps to the maxima of the f0(0)-weighted lattice sums of the
        reflections chosen by _refine_family_basis, one pass over the chunks
        per step (n_iter + 1 passes), then B by least squares.  Sub-box samples
        give G to ~1e-7 relative on generated samples whose lattice is not
        uniform at that level; this gives the best-fit lattice of all the
        family's atoms.  A family keeps its basis unless every |S| rises.
        """
        todo = [fi for fi, f in enumerate(families) if (f.get("refine") or {}).get("refined")]
        if not todo:
            return
        # interior tiles only: a tile's sub-box may hold one family while the rest
        # of the tile holds a boundary, so its neighbours must hold that family too
        kmap = {tuple(int(v) for v in ta["key"][t]): t for t in range(len(tile_comps))}
        tile_fam = np.full(len(tile_comps), -1, dtype=np.int64)
        for t, c in enumerate(tile_comps):
            fs = {f for _, f in c}
            if len(fs) != 1:
                continue
            f0_ = next(iter(fs))
            kt = ta["key"][t]
            ok_ = True
            for d in itertools.product((-1, 0, 1), repeat=3):
                t2 = kmap.get((int(kt[0]) + d[0], int(kt[1]) + d[1], int(kt[2]) + d[2]))
                if t2 is not None and tile_comps[t2] and {f for _, f in tile_comps[t2]} != {f0_}:
                    ok_ = False
                    break
            if ok_:
                tile_fam[t] = f0_
        todo = [fi for fi in todo if np.any(tile_fam == fi)]
        if not todo:
            return
        R = np.asarray(stage.rotation, np.float64)
        T = np.asarray(stage.translation, np.float64)
        L, origin = float(ta["tile_A"]), np.asarray(ta["origin"], np.float64)
        n_t, strides, codes = ta["n_t"], ta["strides"], ta["codes"]
        H = {fi: np.asarray(families[fi]["refine"]["hkl"], np.float64) for fi in todo}
        G = {fi: H[fi] @ families[fi]["B"] for fi in todo}
        ctr = {fi: np.asarray(families[fi]["centre"], np.float64) for fi in todo}
        step = {fi: 0.25 / max(float(families[fi].get("extent_A") or L), 1.0) for fi in todo}
        pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        h = self._to_host
        S_first = {}
        for it in range(int(n_iter) + 1):
            acc = {fi: [np.zeros(len(H[fi]), complex), np.zeros((3, len(H[fi])), complex),
                        np.zeros((6, len(H[fi])), complex), 0.0] for fi in todo}
            for cid in range(1, int(sample.chunk_total or 0) + 1):
                pos = sample.load_chunk_positions(cid, use_gpu=False)
                if pos is None or len(pos) == 0:
                    continue
                p = np.asarray(pos, np.float64) @ R.T + T
                k = np.clip(np.floor((p - origin) / L).astype(np.int64), 0, n_t - 1) @ strides
                fa = tile_fam[np.clip(np.searchsorted(codes, k), 0, len(codes) - 1)]
                fa[codes[np.clip(np.searchsorted(codes, k), 0, len(codes) - 1)] != k] = -1
                if not np.any(np.isin(fa, todo)):
                    continue
                labs, inv = np.unique(np.asarray(sample.load_chunk_species(cid, use_gpu=False)).astype(str),
                                      return_inverse=True)
                W = np.array([float(f0z.get(str(el), 1.0)) for el in labs])[inv.ravel()]
                for fi in todo:
                    sel = np.flatnonzero(fa == fi)
                    for a0 in range(0, sel.size, 2_000_000):
                        s_ = sel[a0:a0 + 2_000_000]
                        X = xp.asarray(p[s_] - ctr[fi])
                        w = xp.asarray(W[s_])[:, None] * xp.exp(-2j * np.pi * (X @ xp.asarray(G[fi].T)))
                        acc[fi][0] += h(w.sum(axis=0))
                        acc[fi][1] += h(X.T @ w)
                        acc[fi][2] += h(xp.stack([(X[:, i] * X[:, j]) @ w for i, j in pairs]))
                        acc[fi][3] += float(W[s_].sum())
                        del X, w
            for fi in todo:
                S0, S1, S2, W0 = acc[fi]
                if it == 0:
                    S_first[fi] = np.abs(S0) / max(W0, 1e-300)
                if it == int(n_iter):
                    S_last = np.abs(S0) / max(W0, 1e-300)
                    fam = families[fi]
                    fam["refine"]["all_atoms_S_before"] = S_first[fi].tolist()
                    fam["refine"]["all_atoms_S_after"] = S_last.tolist()
                    if W0 > 0 and np.all(S_last >= S_first[fi] - 1e-12):
                        Bn = np.linalg.lstsq(H[fi], G[fi], rcond=None)[0]
                        fam["refine"]["all_atoms_dB_rel"] = float(np.linalg.norm(Bn - fam["B"]) / np.linalg.norm(fam["B"]))
                        fam["B"] = Bn
                        fam["refine"]["all_atoms"] = True
                    else:
                        fam["refine"]["all_atoms"] = False
                    continue
                if W0 <= 0:
                    continue
                grad = 4.0 * np.pi * np.imag(np.conj(S0)[None, :] * S1)
                full = np.empty((3, 3, len(S0)), dtype=np.complex128)
                for q, (i, j) in enumerate(pairs):
                    full[i, j] = S2[q]
                    full[j, i] = S2[q]
                Hm = np.moveaxis(8.0 * np.pi ** 2 * np.real(S1[:, None, :] * np.conj(S1)[None, :, :]
                                                            - np.conj(S0)[None, None, :] * full), 2, 0)
                neg = np.linalg.eigvalsh(Hm).max(axis=1) < 0.0
                d = np.zeros_like(G[fi])
                if neg.any():
                    d[neg] = -np.linalg.solve(Hm[neg], grad.T[neg][..., None])[..., 0]
                G[fi] = G[fi] + np.clip(d, -step[fi], step[fi])

    def _refine_family_basis(self, B, P, spc, f0z, xp, n_refl=6, s_min=0.3):
        """
        Basis of a lattice family refined on all its sampled atoms (the tiles'
        mean carries the ~1e-7 noise of single sub-boxes): the n_refl
        strongest lattice vectors with |h_i| <= 2 and |S| / S(0) >= s_min,
        f0(0)-weighted, refined by _refine_lattice_peaks, then B by least
        squares.  Kept only with three non-coplanar reflections and a refined
        |S| not below the starting one.

        Returns (B, info dict).
        """
        B = np.asarray(B, np.float64)
        if P.shape[0] < 100:
            return B, {"refined": False, "reason": "too few atoms"}
        labs, inv = np.unique(spc, return_inverse=True)
        W = np.array([float(f0z.get(str(el), 1.0)) for el in labs])[inv.ravel()]
        H = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        H = H[[tuple(h) > (0, 0, 0) for h in H.tolist()]]            # one of each +-h pair
        G = H[:, 0:1] * B[0] + H[:, 1:2] * B[1] + H[:, 2:3] * B[2]
        X = xp.asarray(P)
        Wg = xp.asarray(W)
        S = np.abs(self._to_host((Wg[:, None] * xp.exp(-2j * np.pi * (X @ xp.asarray(G.T)))).sum(axis=0))) / W.sum()
        # strongest first, shorter first among equals (a static lattice has |S| ~ 1
        # everywhere); a non-coplanar triple before the rest
        order = []
        for i in np.lexsort((np.linalg.norm(G, axis=1), -np.round(S, 3))):
            if S[i] < s_min or len(order) >= int(n_refl):
                continue
            if len(order) >= 3 or np.linalg.matrix_rank(H[order + [int(i)]].astype(float)) == len(order) + 1:
                order.append(int(i))
        if len(order) < 3:
            return B, {"refined": False, "reason": "fewer than 3 strong non-coplanar reflections"}
        ext = float(np.max(np.ptp(P, axis=0)))
        Gr, Sr = self._refine_lattice_peaks(P, W, G[order], 0.25 / max(ext, 1.0), xp, n_iter=6)
        if np.any(Sr < S[order] - 1e-9):
            return B, {"refined": False, "reason": "refinement lowered |S|"}
        Bn = np.linalg.lstsq(H[order].astype(float), Gr, rcond=None)[0]
        return Bn, {"refined": True, "hkl": H[order].tolist(), "S_before": S[order].tolist(), "S_after": Sr.tolist(),
                    "dB_rel": float(np.linalg.norm(Bn - B) / np.linalg.norm(B)),
                    "resid_A": float(np.abs(Gr - H[order] @ Bn).max())}

    def _crystal_families(self, stage, crystals):
        """Lattice families of Crystal objects: conventional reciprocal basis (as _auto_select_beams), exact F_G."""
        lam_A = float(self._wavelength) * 1e10
        R_stage = np.asarray(stage.rotation, dtype=np.float64)
        f0db = self.parse_f0_db_all('f0_WaasKirf.dat')
        f12db = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')
        fams = []
        for cr in crystals:
            lat_lab = R_stage @ np.asarray(cr.lattice_matrix_conventional, dtype=np.float64).T
            V = float(cr.lattice_volume_conventional)
            recip = np.zeros((3, 3), dtype=np.float64)
            for i in range(3):
                recip[i] = np.cross(lat_lab[:, (i + 1) % 3], lat_lab[:, (i + 2) % 3]) / V
            frac = np.asarray(cr._lattice_atom_fractional_conventional, dtype=np.float64)
            spc = [str(s) for s in cr._species_conventional]
            wk = np.array([np.asarray(f0db[s], dtype=np.float64) for s in spc])
            anom = np.array([complex(self.anomalous_term(self._energy, f12db[s])) if s in f12db else 0j
                             for s in spc])

            def F_fn(H, gmag, wk=wk, anom=anom, frac=frac):
                ss = (0.5 * np.asarray(gmag, np.float64)[:, None]) ** 2
                f0 = wk[None, :, 5] + np.sum(wk[None, :, :5] * np.exp(-wk[None, :, 6:11] * ss[..., None]), axis=2)
                ph = np.exp(-2j * np.pi * (np.asarray(H, np.float64) @ frac.T))
                return np.sum((f0 + anom[None, :]) * ph, axis=1)

            F0 = abs(F_fn(np.zeros((1, 3)), np.zeros(1))[0])
            fams.append({"B": recip, "source": "crystal", "crystal": cr, "F_fn": F_fn, "F0": F0,
                         "chi0": 2.8179403262e-5 * lam_A * lam_A / (np.pi * V) * F0, "extent_A": None,
                         "domains": [], "tiles": []})
        return fams

    def _adaptive_families(self, sample, stage, sp):
        """Domain table: discovery (memoised per sample, stage and settings) or sp['domains'] crystals."""
        doms = sp.get("domains", "auto")
        if doms is not None and not isinstance(doms, str):
            return {"families": self._crystal_families(stage, list(doms)), "domains": [], "tiles": None,
                    "source": "crystals", "t_s": 0.0}
        if not getattr(self, "_domain_memo_on", True):
            return dict(self._discover_domains(sample, stage, sp), source="atoms")
        key = (id(sample), int(sample.chunk_total or 0), getattr(sample, "path", None),
               repr(getattr(sample, "temp_params", None)),
               np.asarray(stage.rotation, np.float64).tobytes(), np.asarray(stage.translation, np.float64).tobytes(),
               float(self._wavelength), float(getattr(self, "_beam_du", 0.0) or 0.0),
               float(getattr(self, "_beam_dv", 0.0) or 0.0),
               tuple(sorted((k, v) for k, v in sp.items() if k in (
                   "tile_A", "sub_A", "grid_A", "n_peaks", "s_min", "min_atoms", "phi_max", "fam_max_atoms",
                   "merge_tiles", "merge_loose", "refine_all_atoms"))))
        memo = getattr(self, "_domain_memo", None)
        if memo is None:
            memo = self._domain_memo = {}
        if key not in memo:
            if len(memo) >= 4:
                memo.pop(next(iter(memo)))
            memo[key] = dict(self._discover_domains(sample, stage, sp), source="atoms")
        return memo[key]

    def _family_F_ratio(self, fam, H, G, batch=32):
        """|F_G / F_0| of a family: crystal basis, or the f-weighted lattice sum of its sampled atoms."""
        G = np.asarray(G, np.float64).reshape(-1, 3)
        gm = np.linalg.norm(G, axis=1)
        if fam.get("source") == "crystal":
            return np.abs(fam["F_fn"](H, gm)) / max(fam["F0"], 1e-300)
        P, spc = fam["pos"], fam["spc"]
        if P.shape[0] == 0:
            return np.ones(G.shape[0])
        xp = self._array_module()
        labs, inv = np.unique(spc, return_inverse=True)
        inv = inv.ravel()
        f0 = np.array([self._f_complex(str(el), 0.0) for el in labs])
        S0 = abs(np.sum(f0[inv]))
        X = xp.asarray(P)
        code = xp.asarray(inv)
        out = np.zeros(G.shape[0])
        for b0 in range(0, G.shape[0], batch):
            Gb = G[b0:b0 + batch]
            ftab = xp.asarray(np.array([[self._f_complex(str(el), float(g)) for g in gm[b0:b0 + batch]]
                                        for el in labs]))
            w = ftab[code] * xp.exp(-2j * np.pi * (X @ xp.asarray(Gb.T)))
            out[b0:b0 + batch] = np.abs(self._to_host(w.sum(axis=0)))
        return out / max(S0, 1e-300)

    def _adaptive_candidates(self, fams, beams, sp, pitch):
        """
        Channels k_c = k_n + 2 pi G for every beam n and every G of every lattice
        family with 0 < |G| <= 2 / lambda whose carrier does not merge with an
        existing beam (|k_c - k_m| pitch > phi_max).  Kept when the bound on the
        Born parameter, min(k |chi_G| / (|gamma_c| |dc_c|), k |chi_G| t / (2 |gamma_c|)),
        reaches b_screen; |chi_G| = chi_0 |F_G / F_0| >= chi_0 F_min (t the
        family's extent along the beam).  dc_c is the excitation-error rate
        along the march axis, backward root for gamma_c < 0.  Channels with the
        same parent and carrier are listed once.

        Returns list of dicts: parent, family, hkl (family basis), G_rel, G
        (total, 1/A lab), k, gamma, dc, F_ratio, chi, bound, direction
        ("forward", "backward" or "grazing").
        """
        lam_A = float(self._wavelength) * 1e10
        kA = 2.0 * np.pi / lam_A
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        gmin, b_scr, phi = float(sp["gamma_min"]), float(sp["b_screen"]), float(sp["phi_max"])
        Gmax = 2.0 / lam_A
        kb = np.array([np.asarray(b["k"], np.float64) for b in beams])
        out = []
        for fi, fam in enumerate(fams):
            B = np.asarray(fam["B"], np.float64)
            hm = np.ceil(Gmax * np.linalg.norm(np.linalg.inv(B).T, axis=1)).astype(np.int64)
            H = np.stack(np.meshgrid(*[np.arange(-h, h + 1) for h in hm], indexing="ij"), -1).reshape(-1, 3)
            G = H[:, 0:1] * B[0] + H[:, 1:2] * B[1] + H[:, 2:3] * B[2]
            gm = np.linalg.norm(G, axis=1)
            sel = (gm > 1e-9) & (gm <= Gmax)
            H, G = H[sel], G[sel]
            chi0 = float(fam["chi0"])
            t_f = float(fam["extent_A"]) if fam.get("extent_A") else np.inf
            rows = []
            for n in range(len(beams)):
                kc = kb[n][None, :] + 2.0 * np.pi * G
                kax = kc @ k_hat
                kt2 = np.einsum("ij,ij->i", kc, kc) - kax * kax
                gam = kax / kA
                root = np.sqrt(np.maximum(kA * kA - kt2, 0.0))
                dc = np.where(gam >= 0.0, root - kax, -root - kax)
                ga = np.maximum(np.abs(gam), gmin)
                bnd = np.minimum(kA * 1.5 * chi0 / (ga * np.maximum(np.abs(dc), 1e-30)),
                                 kA * 1.5 * chi0 * t_f / (2.0 * ga))
                dist = np.min(np.linalg.norm(kc[:, None, :] - kb[None, :, :], axis=2), axis=1)
                for i in np.flatnonzero((bnd >= b_scr) & (dist * pitch > phi)).tolist():
                    rows.append((n, i, kc[i], float(gam[i]), float(dc[i]), float(ga[i])))
            if not rows:
                continue
            ui = np.unique([r[1] for r in rows])
            Fr = np.zeros(H.shape[0])
            Fr[ui] = self._family_F_ratio(fam, H[ui], G[ui])
            for n, i, kc, gam, dc, ga in rows:
                if Fr[i] < float(sp["F_min"]):
                    continue
                chi = chi0 * Fr[i]
                bnd = min(kA * chi / (ga * max(abs(dc), 1e-30)), kA * chi * t_f / (2.0 * ga))
                if bnd < b_scr:
                    continue
                out.append({"parent": n, "family": fi, "hkl": tuple(int(v) for v in H[i]),
                            "G_rel": G[i].copy(), "G": np.asarray(beams[n]["G"], np.float64) + G[i],
                            "k": kc.copy(), "gamma": gam, "dc": dc, "F_ratio": float(Fr[i]), "chi": float(chi),
                            "bound": float(bnd),
                            "direction": "forward" if gam > gmin else ("backward" if gam < -gmin else "grazing")})
        out.sort(key=lambda c: -c["bound"])
        uniq = []
        for c in out:
            if not any(u["parent"] == c["parent"] and np.linalg.norm(u["k"] - c["k"]) * pitch <= phi for u in uniq):
                uniq.append(c)
        return uniq

    def _adaptive_screen(self, sample, stage, cache, cands, batch_atoms=500_000, batch_cands=16):
        """
        First-order amplitude of each candidate channel along every beam-grid
        column, driven by the stored pass-1 envelope of its parent n:
            a_c = (k / 2 |gamma_c|) (r_e lambda^2 / (pi du dv))
                  |sum_j w_j f_j(|G|) exp(-2 pi i G.r_j - i dc_c s_j) E_n(r_j)|,
        w_j the bilinear weight of atom j on the column, s_j its depth.  Sets
        cand["b_abs"] = max a_c and cand["b"] = b_abs / max |E_n| in place.
        """
        if not cands:
            return cands
        lam_A = float(self._wavelength) * 1e10
        kA = 2.0 * np.pi / lam_A
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        store = cache["env_store"]
        edges = np.asarray(cache["edges_A"], dtype=np.float64)
        n_final = int(cache["n_final"])
        periodic = bool(cache.get("periodic", False))
        s0 = float(cache["depth_bounds"][0])
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        NG = NyB * NzB
        M = int(store.shape[1])
        maxE = np.zeros(M)
        for bnd in range(int(store.shape[0])):
            maxE = np.maximum(maxE, np.abs(np.asarray(store[bnd])).reshape(M, -1).max(axis=1))
        nc = len(cands)
        Gc = np.array([c["G_rel"] for c in cands], dtype=np.float64)
        gmag = np.linalg.norm(Gc, axis=1)
        dcv = np.array([c["dc"] for c in cands], dtype=np.float64)
        par = np.array([c["parent"] for c in cands], dtype=np.int64)
        acc_re = cp.zeros(nc * NG, dtype=cp.float64)
        acc_im = cp.zeros(nc * NG, dtype=cp.float64)
        R = np.asarray(stage.rotation, np.float64)
        T = np.asarray(stage.translation, np.float64)
        kh_g = cp.asarray(k_hat)
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            tbls = self._build_atom_table_for_multislice(sample, stage, edges, n_final, only_chunks=[cid],
                                                         keep_order=True)
            if tbls is None or cid not in tbls:
                continue
            tbl = tbls[cid]
            N = int(tbl["N_total"])
            if N == 0:
                continue
            amps = self._sample_envelopes_from_store(store, tbl, n_final, NyB, NzB, M, periodic=periodic)
            p64 = (np.asarray(sample.load_chunk_positions(cid, use_gpu=False), np.float64) @ R.T + T)[tbl["order"]]
            labs, inv = np.unique(np.asarray(tbl["all_spc"]).astype(str), return_inverse=True)
            ftab = cp.asarray(np.array([[self._f_complex(str(el), float(g)) for g in gmag] for el in labs]))
            code = cp.asarray(inv.ravel())
            iu = cp.asarray(tbl["iu_int"]).astype(cp.int64)
            iv = cp.asarray(tbl["iv_int"]).astype(cp.int64)
            fu = cp.asarray(tbl["iu_frac"], dtype=cp.float64)
            fv = cp.asarray(tbl["iv_frac"], dtype=cp.float64)
            nodes = []
            for du_, dv_, wgt in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)),
                                  (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
                ii, jj = iu + du_, iv + dv_
                if periodic:
                    nodes.append(((ii % NyB) * NzB + (jj % NzB), wgt, None))
                else:
                    ok = (ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB)
                    nodes.append((cp.where(ok, ii * NzB + jj, 0), wgt, ok))
            del iu, iv, fu, fv
            for a0 in range(0, N, int(batch_atoms)):
                a1 = min(N, a0 + int(batch_atoms))
                pg = cp.asarray(p64[a0:a1])
                sg = pg @ kh_g - s0
                for c0 in range(0, nc, int(batch_cands)):
                    c1 = min(nc, c0 + int(batch_cands))
                    ph = (-2.0 * np.pi) * (pg @ cp.asarray(Gc[c0:c1].T)) - sg[:, None] * cp.asarray(dcv[c0:c1])[None, :]
                    w = cp.exp(1j * ph) * ftab[code[a0:a1]][:, c0:c1] * amps[a0:a1][:, cp.asarray(par[c0:c1])]
                    cidx = cp.arange(c0, c1, dtype=cp.int64)[None, :] * NG
                    for flat, wgt, ok in nodes:
                        v = w * wgt[a0:a1, None]
                        idx = flat[a0:a1, None] + cidx
                        if ok is not None:
                            v = cp.where(ok[a0:a1, None], v, 0.0)
                        cupyx.scatter_add(acc_re, idx.ravel(), v.real.ravel())
                        cupyx.scatter_add(acc_im, idx.ravel(), v.imag.ravel())
                    del ph, w
                del pg, sg
            del amps, nodes, ftab, code, p64, tbl, tbls
            cp.get_default_memory_pool().free_all_blocks()
        amax = cp.asnumpy(cp.sqrt(acc_re * acc_re + acc_im * acc_im).reshape(nc, NG).max(axis=1))
        del acc_re, acc_im
        pref = 2.81794092e-5 * lam_A * lam_A / (np.pi * float(self._beam_du) * float(self._beam_dv))
        for i, c in enumerate(cands):
            ga = max(abs(c["gamma"]), 1e-12)
            c["b_abs"] = float(kA / (2.0 * ga) * pref * amax[i])
            c["b"] = float(c["b_abs"] / max(maxE[c["parent"]], 1e-300))
            c["max_E_parent"] = float(maxE[c["parent"]])
        return cands

    def _adaptive_dynamical(self, sample, detector, stage, spec, call_kw):
        """
        Closure loop of the adaptive beam set (adaptive_beams_plan.md 3.5).

        1. lattice families (_discover_domains, or spec['domains'] crystals);
        2. pass 1 with the current beams (pass1_only);
        3. candidates on every beam's Ewald sphere in every family
           (_adaptive_candidates), screened by the first-order amplitude driven
           by the stored parent envelope (_adaptive_screen); forward channels
           with b >= b_add and b_abs >= b_abs_min join, strongest first, one per
           carrier;
        4. repeat 2-3 until none joins (caps max_iter, max_beams, reported).
        Pass 2 runs on the last pass-1 store.  Backward (Bragg-case) and grazing
        channels stay first order.  diagnostics['adaptive_beams'] holds the
        domain table, beam tree, candidates per iteration, b_max_excluded and
        sum_b2_excluded (last screen), and times.
        """
        sp = dict(self.ADAPTIVE_DEFAULTS)
        if isinstance(spec, dict):
            unknown = sorted(set(spec) - set(sp))
            if unknown:
                raise KeyError(f"unknown adaptive_beams settings {unknown}; known: {sorted(sp)}")
            sp.update(spec)
        t0 = time.time()
        kw = dict(call_kw)
        user_cache = kw.pop("pass1_cache", None)
        pass1_only = bool(kw.pop("pass1_only", False))
        user_diag = kw.pop("diagnostics", None)
        g_init = kw.pop("g_vectors", None)
        for k in ("M", "crystal", "extend_beams", "adaptive_beams"):
            kw.pop(k, None)
        lam_A = float(self._wavelength) * 1e10
        kA = 2.0 * np.pi / lam_A
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        pitch = float(max(float(self._beam_du), float(self._beam_dv)))
        phi = float(sp["phi_max"])

        dom = self._adaptive_families(sample, stage, sp)
        fams = dom["families"]
        t_disc = time.time() - t0
        beams = [{"index": 0, "parent": None, "family": None, "hkl": (0, 0, 0), "G": np.zeros(3),
                  "k": kA * k_hat, "b": None, "b_abs": None, "iteration": 0}]
        for g in (g_init or []):
            g = np.asarray(g, np.float64)
            beams.append({"index": len(beams), "parent": 0, "family": None, "hkl": None, "G": g,
                          "k": kA * k_hat + 2.0 * np.pi * g, "b": None, "b_abs": None, "iteration": 0,
                          "given": True})
        keep_keys = ("store_all", "store_chi", "store_row", "store_atom_amps")
        iters, cands, cache, d_it, capped = [], [], None, {}, False
        for it in range(int(sp["max_iter"]) + 1):
            if cache is not None:
                self.release_pass1_cache(cache)
            cache = {}
            d_it = ({k: user_diag[k] for k in keep_keys if k in user_diag}
                    if isinstance(user_diag, dict) else {})
            t1 = time.time()
            gv = [b["G"] for b in beams[1:]]
            self.atomic_scattering_dynamical(sample, detector, stage, M=len(beams), g_vectors=(gv or None),
                                             pass1_cache=cache, pass1_only=True, diagnostics=d_it,
                                             adaptive_beams=False, extend_beams=False, **kw)
            t_p1 = time.time() - t1
            t2 = time.time()
            cands = self._adaptive_candidates(fams, beams, sp, pitch)
            self._adaptive_screen(sample, stage, cache, [c for c in cands if c["direction"] != "grazing"])
            t_scr = time.time() - t2
            strong = sorted([c for c in cands if c["direction"] == "forward" and c.get("b", 0.0) >= float(sp["b_add"])
                             and c.get("b_abs", 0.0) >= float(sp["b_abs_min"])], key=lambda c: -c["b"])
            join = []
            for c in strong:
                if not any(np.linalg.norm(c["k"] - j["k"]) * pitch <= phi for j in join):
                    join.append(c)
            room = int(sp["max_beams"]) - len(beams)
            if len(join) > max(room, 0):
                capped = True
                join = join[:max(room, 0)]
            if it == int(sp["max_iter"]) and join:
                capped = True
                join = []
            excl = [c for c in cands if "b" in c and not any(c is j for j in join)]
            iters.append({"iteration": it, "M": len(beams), "t_pass1_s": t_p1, "t_screen_s": t_scr,
                          "n_candidates": len(cands), "n_screened": int(sum(1 for c in cands if "b" in c)),
                          "joined": [{k: c[k] for k in ("parent", "family", "hkl", "b", "b_abs")} for c in join],
                          "screened": sorted([dict({k: c[k] for k in ("parent", "family", "hkl", "b", "b_abs",
                                                                      "direction")},
                                                   joined=any(c is j for j in join)) for c in cands if "b" in c],
                                             key=lambda r: -r["b"])[:24],
                          "b_max_excluded": float(max((c["b"] for c in excl), default=0.0))})
            self._log("normal", f"[beam] adaptive beams, iteration {it}: M = {len(beams)}, "
                                f"{iters[-1]['n_screened']} channels screened, {len(join)} joined, "
                                f"b_max_excluded {iters[-1]['b_max_excluded']:.3f} "
                                f"(pass 1 {t_p1:.1f} s, screen {t_scr:.1f} s)")
            if not join:
                break
            for c in join:
                beams.append({"index": len(beams), "parent": c["parent"], "family": c["family"], "hkl": c["hkl"],
                              "G": c["G"], "k": c["k"], "b": c["b"], "b_abs": c["b_abs"], "iteration": it + 1})
        excl = [c for c in cands if "b" in c]
        info = {"settings": {k: v for k, v in sp.items() if k != "domains"},
                "domain_source": dom.get("source"), "discovery": dom, "t_discovery_s": t_disc,
                "beams": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in b.items()} for b in beams],
                "iterations": iters, "capped": capped,
                "excluded": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
                             for c in excl],
                "grazing": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
                            for c in cands if c["direction"] == "grazing"],
                "b_max_excluded": float(max((c["b"] for c in excl), default=0.0)),
                "sum_b2_excluded": float(sum(c["b"] ** 2 for c in excl)),
                "b_screen_bound": float(sp["b_screen"]),
                "grazing_bound_max": float(max((c["bound"] for c in cands if c["direction"] == "grazing"),
                                               default=0.0))}
        if isinstance(user_diag, dict):
            user_diag.update(d_it)
            user_diag["adaptive_beams"] = info
        gv = [b["G"] for b in beams[1:]]
        try:
            if pass1_only:
                return None
            d2 = ({k: user_diag[k] for k in keep_keys if k in user_diag}
                  if isinstance(user_diag, dict) else None)
            res = self.atomic_scattering_dynamical(sample, detector, stage, M=len(beams), g_vectors=(gv or None),
                                                   pass1_cache=cache, diagnostics=d2,
                                                   adaptive_beams=False, extend_beams=False, **kw)
            if isinstance(user_diag, dict):
                user_diag.update({k: v for k, v in d2.items() if v is not None})
            info["t_total_s"] = time.time() - t0
            return res
        finally:
            if isinstance(user_cache, dict):
                user_cache.update(cache)
            else:
                self.release_pass1_cache(cache)

    @staticmethod
    def release_pass1_cache(cache):
        """Free a filled pass1_cache, including an on-disk envelope store."""
        if not isinstance(cache, dict):
            return
        path = cache.get("env_path")
        cache.pop("env_store", None)
        cache.clear()
        if path:
            import gc
            gc.collect()
            try:
                os.remove(path)
            except OSError:
                pass

    def atomic_scattering_dynamical_thermal(self, sample, detector, stage, n_snapshots=8,
                                            seeds=None, pass1="average", tds_absorption=False,
                                            snapshot_callback=None, **kwargs):
        """
        Frozen-phonon average of the dynamical scattering.

        The sample's thermal model (set_temperature_phonon, _einstein,
        _debye or 'gaussian') displaces the atoms on load, one realisation
        per snapshot seed.  pass1="average": the maps and the multislice run
        once on the static positions with the Debye-Waller factor
        exp(-2 pi^2 |g|^2 <u_x^2>) of that model (with ``tds_absorption`` also
        the absorption by the thermal diffuse scattering), and each snapshot
        runs pass 2 only.  pass1="snapshot" repeats the whole calculation per
        snapshot, so displacement waves longer than the cell pitch are also
        propagated dynamically.

        Args:
            n_snapshots (int): Snapshots when ``seeds`` is None (seeds
                temp_params[3] + 0, 1, ...).
            snapshot_callback: optional callable (seed, psi) per snapshot.
            **kwargs: passed to atomic_scattering_dynamical.

        Returns:
            dict: I_mean <|psi|^2>, psi_mean <psi>, I_coherent |<psi>|^2,
            I_diffuse (<|psi|^2> - |<psi>|^2) n / (n - 1), seeds, msd_A2,
            t_pass1_s, t_snapshot_s (list).
        """
        import time as _time
        if not getattr(sample, "enable_temp", False):
            raise ValueError("atomic_scattering_dynamical_thermal: no thermal model on the sample")
        tp = list(sample.temp_params)
        if seeds is None:
            base = int(tp[3]) if tp[3] is not None else 0
            seeds = [base + i for i in range(int(n_snapshots))]
        seeds = [int(s) for s in seeds]
        msd = float(sample.thermal_msd())
        cache, t1, times = None, 0.0, []
        I_sum, E_sum = None, None
        try:
            if str(pass1).lower() == "average":
                cache = {}
                sample.enable_temp = False
                kw1 = dict(kwargs)
                kw1["debye_waller_sigma2"] = msd
                if tds_absorption:
                    da = kw1.get("diffuse_absorption")
                    da = dict(da) if isinstance(da, dict) else {}
                    da["sigma2"] = msd
                    kw1["diffuse_absorption"] = da
                t0 = _time.time()
                self.atomic_scattering_dynamical(sample, detector, stage, pass1_cache=cache,
                                                 pass1_only=True, **kw1)
                t1 = _time.time() - t0
                sample.enable_temp = True
            for s in seeds:
                sample.temp_params = [tp[0], tp[1], tp[2], s]
                t0 = _time.time()
                psi = self.atomic_scattering_dynamical(sample, detector, stage, pass1_cache=cache,
                                                       **kwargs)
                times.append(_time.time() - t0)
                I = np.abs(psi).astype(np.float64) ** 2
                I_sum = I if I_sum is None else I_sum + I
                E_sum = psi.astype(np.complex128) if E_sum is None else E_sum + psi
                if snapshot_callback is not None:
                    snapshot_callback(s, psi)
        finally:
            sample.enable_temp = True
            sample.temp_params = tp
            if cache is not None:
                self.release_pass1_cache(cache)
        n = len(seeds)
        I_mean = I_sum / n
        E_mean = E_sum / n
        I_coh = np.abs(E_mean) ** 2
        I_dif = (I_mean - I_coh) * (n / max(n - 1, 1))
        return {"I_mean": I_mean, "psi_mean": E_mean, "I_coherent": I_coh, "I_diffuse": I_dif,
                "seeds": seeds, "msd_A2": msd, "t_pass1_s": t1, "t_snapshot_s": times}

    _FLUOR_SUM_SRC = r'''
extern "C" __global__
void fluor_depth_sum(const int nd, const int nb,
                     const double* __restrict__ dep,
                     const double* __restrict__ W,
                     const double* __restrict__ S,
                     const double* __restrict__ tab,
                     const int* __restrict__ kidx,
                     double* __restrict__ out)
{
    // tab per direction: sg, exit plane (A), Im kappa (1/A), |t|^2,
    // l1, l2 (re, im, 1/A), z1, z2 (A), a1, a2, b1, b2 (re, im).
    // Depths in double, the bounded scaled exponentials in float, sums in double.
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nd) return;
    const double* t = tab + (size_t)i * 18;
    const double sg = t[0], bnd = t[1];
    const int k = kidx[i];
    double acc = 0.0;
    if (k < 0) {
        const double ki2 = 2.0 * t[2];
        for (int b = 0; b < nb; ++b) {
            const double w = W[b];
            if (w == 0.0) continue;
            double d = sg * (bnd - dep[b]);
            d = d > 0.0 ? d : 0.0;
            acc += w * (double)expf((float)(-ki2 * d));
        }
        acc *= t[3];
    } else {
        const double* Sk = S + (size_t)k * nb * 2;
        const float l1r = (float)t[4], l1i = (float)t[5], l2r = (float)t[6], l2i = (float)t[7];
        const float a1r = (float)t[10], a1i = (float)t[11], a2r = (float)t[12], a2i = (float)t[13];
        const float b1r = (float)t[14], b1i = (float)t[15], b2r = (float)t[16], b2i = (float)t[17];
        for (int b = 0; b < nb; ++b) {
            const double w = W[b];
            if (w == 0.0) continue;
            double d = sg * (bnd - dep[b]);
            d = d > 0.0 ? d : 0.0;
            const float x1 = (float)(d - t[8]), x2 = (float)(d - t[9]);
            float s1, c1, s2, c2;
            const float m1 = expf(l1r * x1), m2 = expf(l2r * x2);
            sincosf(l1i * x1, &s1, &c1);
            sincosf(l2i * x2, &s2, &c2);
            const float e1r = m1 * c1, e1i = m1 * s1, e2r = m2 * c2, e2i = m2 * s2;
            const float A0r = a1r * e1r - a1i * e1i + a2r * e2r - a2i * e2i;
            const float A0i = a1r * e1i + a1i * e1r + a2r * e2i + a2i * e2r;
            const float Agr = b1r * e1r - b1i * e1i + b2r * e2r - b2i * e2i;
            const float Agi = b1r * e1i + b1i * e1r + b2r * e2i + b2i * e2r;
            const double cr = (double)(A0r * Agr + A0i * Agi);
            const double ci = (double)(A0r * Agi - A0i * Agr);
            acc += w * (double)(A0r * A0r + A0i * A0i + Agr * Agr + Agi * Agi)
                   + 2.0 * (cr * Sk[2 * b] - ci * Sk[2 * b + 1]);
        }
    }
    out[i] = acc;
}
'''

    @staticmethod
    def _fluor_direction_table(tb, gk, rank=0):
        """Per-direction rows of fluor_depth_sum (A units) from outgoing-wave tables; rank r: r-th nearest branch."""
        pixf = np.asarray(tb["pixf"], dtype=np.float64)
        pixb = np.asarray(tb["pixb"] if rank == 0 else tb["pixb_ranks"][rank], dtype=np.float64)
        nd = pixf.shape[0]
        tab = np.zeros((nd, 18), dtype=np.float64)
        tab[:, 0] = pixf[:, 0, 0]
        tab[:, 1] = pixf[:, 0, 1] * 1e10
        tab[:, 2] = pixf[:, 0, 4] * 1e-10
        # parallel to the faces: never leaves (as in the OUT_WAVE kernel)
        tab[:, 3] = np.where(pixf[:, 0, 0] != 0.0, pixf[:, 0, 5] ** 2 + pixf[:, 0, 6] ** 2, 0.0)
        tab[:, 4:8] = pixb[:, 4:8] * 1e-10
        tab[:, 8:10] = pixb[:, 8:10] * 1e10
        tab[:, 10:18] = pixb[:, 10:18]
        kidx = np.full(nd, -1, dtype=np.int32)
        on = pixb[:, 0] > 0.5
        if on.any() and gk:
            gt = pixb[on, 1:4] * 1e-10
            dist = np.stack([np.linalg.norm(gt - g[None, :], axis=1) for g in gk], axis=1)
            kidx[on] = np.argmin(dist, axis=1).astype(np.int32)
        return tab, kidx

    # -------------------------------------------------------------------------
    # Incoherent layers (fluorescence, analytic TDS, Compton): the pass-1
    # excitation summed per depth bin, then the exit absorption per direction.
    # -------------------------------------------------------------------------
    def _pass1_context(self, sample, detector, stage, pass1_cache, faces, kwargs):
        """Pass 1 (reused, or run at target_phase_step 0.03) and face pair 0 of the slab."""
        import time as _time
        t0 = _time.time()
        cache = pass1_cache if isinstance(pass1_cache, dict) else {}
        if "env_store" not in cache:
            kw1 = dict(kwargs)
            kw1.setdefault("target_phase_step", 0.03)
            self.atomic_scattering_dynamical(sample, detector, stage, pass1_cache=cache,
                                             pass1_only=True, **kw1)
        s_min_A, s_max_A = (float(v) for v in cache["depth_bounds"])
        periodic = bool(cache.get("periodic", kwargs.get("periodic_transverse", False)))
        R = np.asarray(stage.rotation, dtype=np.float64)
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        if isinstance(faces, str):
            if periodic:
                n0, lo0, hi0 = k_hat, s_min_A, s_max_A
            else:
                n0 = R[:, 0] / np.linalg.norm(R[:, 0])
                lo, hi = self._sample_face_bounds(sample, stage, [n0])
                lo0, hi0 = float(lo[0]), float(hi[0])
        else:
            n0, lo0, hi0 = faces[0]
            n0 = np.asarray(n0, dtype=np.float64) / np.linalg.norm(n0)
            lo0, hi0 = float(lo0), float(hi0)
        return {"cache": cache, "own_cache": not isinstance(pass1_cache, dict),
                "t_pass1_s": _time.time() - t0, "s_min_A": s_min_A, "s_max_A": s_max_A,
                "periodic": periodic,
                "kernel_radius": cache.get("kernel_radius", kwargs.get("kernel_radius", 0)),
                "R": R, "T": np.asarray(stage.translation, dtype=np.float64), "k_hat": k_hat,
                "face": (n0, lo0, hi0)}

    def _depth_bins(self, sample, stage, ctx, species=None, kossel=None, depth_bin_A=2.0,
                    standing_wave=True):
        """
        Excitation sigma |sum_m E_m exp(2 pi i G_m . r)|^2 of the atoms by the
        pass-1 wavefield, per depth bin along the face normal and species:
        weight W, weight-mean depth and, per Kossel reflection g', the phase sums
        sum |Psi|^2 exp(2 pi i g'.r).  species=None takes every species.
        """
        cache = ctx["cache"]
        env_store, beam_info = cache["env_store"], cache["beam_info"]
        n_final, edges_A = int(cache["n_final"]), cache["edges_A"]
        M = len(beam_info)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        R, T = ctx["R"], ctx["T"]
        n0, lo0, hi0 = ctx["face"]
        db = float(depth_bin_A)
        nb = max(1, int(np.ceil((hi0 - lo0) / db)) + 1)
        gk = [np.asarray(g, dtype=np.float64) for g in (kossel or [])]
        K = len(gk)
        G_g = cp.asarray(np.array([np.asarray(b["G"], np.float64) for b in beam_info]))
        gk_g = [cp.asarray(g) for g in gk]
        n0_g = cp.asarray(n0)
        acc = {}
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            tbls = self._build_atom_table_for_multislice(
                sample, stage, edges_A, n_final, only_chunks=[cid], keep_order=True)
            if tbls is None:
                continue
            tbl = tbls[cid]
            spc = np.asarray(tbl["all_spc"]).astype(str)
            isel = (np.arange(spc.size) if species is None
                    else np.nonzero(np.isin(spc, list(species)))[0])
            if isel.size == 0:
                continue
            amps = self._sample_envelopes_from_store(
                env_store, tbl, n_final, NyB, NzB, M, periodic=ctx["periodic"])
            pos = np.asarray(sample.load_chunk_positions(cid, use_gpu=False),
                             dtype=np.float64)[tbl["order"][isel]]
            pos_g = cp.asarray(pos @ R.T + T)
            amp_g = amps[cp.asarray(isel)].astype(cp.complex128)
            del amps, pos
            if standing_wave and M > 1:
                psi = cp.zeros(isel.size, dtype=cp.complex128)
                for m in range(M):
                    psi += amp_g[:, m] * cp.exp(2j * np.pi * (pos_g @ G_g[m]))
                I_exc = cp.abs(psi) ** 2
                del psi
            else:
                I_exc = cp.sum(cp.abs(amp_g) ** 2, axis=1)
            d = pos_g @ n0_g
            b = cp.clip(cp.floor((d - lo0) / db).astype(cp.int64), 0, nb - 1)
            spc_sel = spc[isel]
            for s in np.unique(spc_sel):
                ms_g = cp.asarray(np.nonzero(spc_sel == s)[0])
                A = acc.setdefault(str(s), {"W": cp.zeros(nb), "D": cp.zeros(nb), "n": 0,
                                            "S": [[cp.zeros(nb), cp.zeros(nb)] for _ in range(K)]})
                w, bb = I_exc[ms_g], b[ms_g]
                A["W"] += cp.bincount(bb, weights=w, minlength=nb)
                A["D"] += cp.bincount(bb, weights=w * d[ms_g], minlength=nb)
                A["n"] += int(ms_g.size)
                for kk in range(K):
                    ph = 2.0 * np.pi * (pos_g[ms_g] @ gk_g[kk])
                    A["S"][kk][0] += cp.bincount(bb, weights=w * cp.cos(ph), minlength=nb)
                    A["S"][kk][1] += cp.bincount(bb, weights=w * cp.sin(ph), minlength=nb)
            del amp_g, pos_g, I_exc, d, b
            cp.get_default_memory_pool().free_all_blocks()
        centres = lo0 + (np.arange(nb) + 0.5) * db
        bins = {}
        for s, A in acc.items():
            W, D = cp.asnumpy(A["W"]), cp.asnumpy(A["D"])
            S = np.zeros((max(K, 1), nb, 2), dtype=np.float64)
            for kk in range(K):
                S[kk, :, 0] = cp.asnumpy(A["S"][kk][0])
                S[kk, :, 1] = cp.asnumpy(A["S"][kk][1])
            bins[s] = {"W": W, "dep": np.where(W > 0, D / np.where(W > 0, W, 1.0), centres),
                       "S": S, "n": A["n"]}
        return {"bins": bins, "nb": nb, "db": db, "centres": centres}

    def _exit_sum(self, sample, stage, ctx, pts, spec, dep, W, S=None, g_sel=(), chig_sel=(),
                  batch_directions=500_000, ranks=1, parts=False):
        """
        sum_b W_b |D(r, d_b)|^2 for the directions of pts (3, n): exit wave of
        the averaged crystal at spec["energy_eV"] (spec: chi0, energy_eV, fresnel,
        kossel_window, far_field_centre) or, near a Kossel reflection of g_sel,
        the two-beam reversed wave with the phase sums S, sigma / pi averaged.
        ranks > 1: the ``ranks`` branches nearest each direction (in Darwin
        half-widths) add, I_0 + sum_r (I_r - I_0), I_0 the uncoupled exit (first
        order in each coupling); ranks = 1: the nearest alone.
        parts: a dict with the total, I_0, I_r (ranks, n), the branch indices
        into g_sel (ranks, n; -1 none) and n_on, instead of (total, n_on).
        """
        import types as _types
        if getattr(self, "_fluor_kern", None) is None:
            self._fluor_kern = cp.RawModule(code=self._FLUOR_SUM_SRC).get_function("fluor_depth_sum")
        kern = self._fluor_kern
        g_sel = list(g_sel)
        nr = max(1, int(ranks)) if g_sel else 1
        pols = ("sigma", "pi") if g_sel else ("sigma",)
        sp = dict(spec, faces=[ctx["face"]], kossel=g_sel, kossel_ranks=nr)
        if g_sel:
            sp["chi_g"] = list(chig_sel)
        nb = int(np.asarray(W).size)
        dep_g = cp.asarray(np.asarray(dep, dtype=np.float64))
        W_g = cp.asarray(np.asarray(W, dtype=np.float64))
        S_g = cp.asarray(np.ascontiguousarray(S if S is not None else np.zeros((1, nb, 2))))
        n = pts.shape[1]
        Ir = np.zeros((nr, n), dtype=np.float64)
        kid = np.full((nr, n), -1, dtype=np.int32)
        need_I0 = bool(g_sel) and (parts or nr > 1)
        I0 = np.zeros(n, dtype=np.float64) if need_I0 else None
        n_on = 0
        bd = int(batch_directions)

        def run(tab, kidx):
            o_g = cp.zeros(tab.shape[0], dtype=cp.float64)
            blk = 128
            kern(((tab.shape[0] + blk - 1) // blk,), (blk,),
                 (np.int32(tab.shape[0]), np.int32(nb), dep_g, W_g, S_g, cp.asarray(tab),
                  cp.asarray(kidx), o_g))
            return cp.asnumpy(o_g)

        for a in range(0, n, bd):
            z = min(n, a + bd)
            sub = _types.SimpleNamespace(pixel_coordinates=pts[:, a:z])
            for pol in pols:
                tb = self._outgoing_wave_tables(sample, stage, sub, [], ctx["periodic"], ctx["s_min_A"],
                                                ctx["s_max_A"], ctx["kernel_radius"], dict(sp, pol=pol))
                for r in range(nr):
                    tab, kidx = self._fluor_direction_table(tb, g_sel, r)
                    if pol == "sigma":
                        # the branch ranking (|alpha| / half width) is the same for pi
                        n_on += int(np.count_nonzero(kidx >= 0)) if r == 0 else 0
                        kid[r, a:z] = kidx
                        if r == 0 and need_I0:
                            # uncoupled exit: polarisation-independent
                            I0[a:z] = run(tab, np.full(z - a, -1, dtype=np.int32))
                    Ir[r, a:z] += run(tab, kidx) / len(pols)
                    del tab, kidx
                del tb
        if nr == 1:
            tot = Ir[0]
        else:
            tot = I0 + np.sum(Ir - I0[None, :], axis=0)
        if parts:
            return {"total": tot, "I0": I0 if I0 is not None else Ir[0], "I_r": Ir, "kidx": kid,
                    "n_on": n_on}
        return tot, n_on

    @staticmethod
    def _detector_points(detector, supersample=1):
        """Pixel points (3, n) with ns x ns sub-points per pixel (pixel-grid interpolation); (pts, Ny, Nz, ns)."""
        Ny, Nz = detector.shape
        mp = np.asarray(detector.pixel_coordinates, dtype=np.float64)
        ns = max(1, int(supersample))
        if ns == 1:
            return mp, Ny, Nz, 1
        P = mp.reshape(3, Nz, Ny)
        dPz = np.gradient(P, axis=1) if Nz > 1 else np.zeros_like(P)
        dPy = np.gradient(P, axis=2) if Ny > 1 else np.zeros_like(P)
        offs = (np.arange(ns) + 0.5) / ns - 0.5
        pts = np.stack([P + oz * dPz + oy * dPy for oz in offs for oy in offs], axis=-1).reshape(3, -1)
        return pts, Ny, Nz, ns

    def _incoherent_polarization(self, r_hat, polarization):
        """Polarization factor of the kernels: None/False 1, "unpolarized", or "beam"/True (create_beam state)."""
        if polarization is None or polarization is False:
            return 1.0
        k_hat = np.asarray(self._direction, dtype=np.float64)
        c2 = (k_hat / np.linalg.norm(k_hat)) @ r_hat
        if str(polarization).lower() == "unpolarized":
            return 0.5 * (1.0 + c2 * c2)
        p, ex, ey, ez = self._polarization_state()
        e_r = np.array([ex, ey, ez]) @ r_hat
        return (1.0 - p) * 0.5 * (1.0 + c2 * c2) + p * (1.0 - e_r * e_r)

    def atomic_fluorescence(self, sample, detector, stage, lines, kossel=None, pass1_cache=None,
                            faces="auto", depth_bin_A=2.0, supersample=1, line_samples=48,
                            line_margin=8.0, line_step_tol=2e-3, standing_wave=True, fresnel=True,
                            kossel_window=None, far_field_centre=None, batch_directions=500_000,
                            kossel_ranks=4, **kwargs):
        """
        Characteristic fluorescence of the emitting species, excited by the
        dynamical wavefield of pass 1 and leaving through the averaged crystal
        at the line energy.

        Atom j of an emitting species absorbs at the rate
            sigma_a |sum_m E_m(r_j) exp(2 pi i G_m . r_j)|^2,
        sigma_a = 2 r_e lambda f''(E_beam), the standing waves of the beam set
        included, and emits isotropically and incoherently the line photons
        of ``yield`` per absorption.  Towards direction r the line leaves
        through face pair 0 as t exp(i kappa d) of the averaged crystal at the
        line energy (I_0) or, near a Kossel reflection g', as the two-beam
        reversed wave |A_0(d) + A_g(d) exp(2 pi i g'.r_j)|^2, sigma and pi
        averaged (tables of ``_outgoing_wave_tables``).  The deviations
        I_g' - I_0 of the ``kossel_ranks`` reflections nearest each direction
        (in Darwin half-widths) add: first order in each coupling, so the 1/alpha
        tails of neighbouring lines add; cores overlap only at many-beam points.
        The emission is incoherent, so the atoms are summed per depth bin
        (weight, weight-mean depth and lattice-phase sums) and the bins per
        direction on the GPU.

        Args:
            lines (list of dict): ``species``, ``energy_eV`` and ``yield``
                (line photons per photoabsorption of the species at the beam
                energy) or ``cross_section_A2`` (line production cross-section
                per atom, A^2); optional ``name``.
            kossel (list or None): g' (1/A, lab, no 2 pi) of the Kossel
                reflections of the lines.
            kossel_ranks (int): reflections per direction whose deviations
                add, nearest first; 1 = the nearest alone.
            pass1_cache (dict or None): filled cache of
                atomic_scattering_dynamical (reused and kept), an empty dict
                (filled by pass 1 with **kwargs and kept) or None (released).
            faces: "auto" (face pair 0 of the outgoing-wave tables) or
                [(normal, lo_A, hi_A)]: the slab the emission leaves.
            depth_bin_A (float): depth bin along the face normal; each bin is
                evaluated at its weight-mean depth.
            supersample (int or "lines"): n x n directions per pixel
                (pixel-grid interpolation), averaged.  "lines": one direction
                per pixel, and on pixels within ``line_margin`` Darwin
                half-widths of Kossel cones each such cone's deviation is its
                pixel integral (``line_samples`` directions across the line,
                that reflection alone; composite midpoint rule over the pixel's
                trapezoidal distribution of r.g' - lambda |g'|^2 / 2, dense
                over the line core) instead of its centre value; the other
                ranks keep their centre values.  Pixel-integrated lines on
                coarse grids.  Where the branch stops (gamma_h^2 = 9 (|chi_0| +
                |alpha|), partner wave near grazing) its tail steps by about
                |chi_g| / alpha; pixels the stop crosses are integrated too when
                that step exceeds ``line_step_tol``.
            standing_wave (bool): False excites with sum_m |E_m|^2 (no
                standing wave).
            **kwargs: atomic_scattering_dynamical arguments for pass 1;
                target_phase_step defaults to 0.03 here, since the excitation
                inherits the linear depth interpolation of the stored
                envelopes, an intensity bias of about -dphi^2 / 6 for a phase
                step dphi per slice (-0.24 % at 0.1, -0.02 % at 0.03).

        Returns:
            dict: line name -> (Nz, Ny) float64 dsigma/dOmega of the line
            (m^2/sr, the units of |psi|^2), and ``info``.
        """
        import time as _time
        ctx = self._pass1_context(sample, detector, stage, pass1_cache, faces, kwargs)
        t0 = _time.time()
        try:
            s_min_A, s_max_A = ctx["s_min_A"], ctx["s_max_A"]
            periodic, kernel_radius = ctx["periodic"], ctx["kernel_radius"]
            k_hat = ctx["k_hat"]
            n0, lo0, hi0 = ctx["face"]
            r_e_A = 2.81794092e-5
            lam_in_A = float(self._wavelength) * 1e10
            db_f1f2 = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')
            lines = [dict(ln) for ln in lines]
            species = sorted({str(ln["species"]) for ln in lines})
            sig_a = {}
            for s in species:
                f2 = (abs(complex(self.anomalous_term(self._energy, db_f1f2[s])).imag)
                      if s in db_f1f2 else 0.0)
                sig_a[s] = 2.0 * r_e_A * lam_in_A * f2
            gk = [np.asarray(g, dtype=np.float64) for g in (kossel or [])]
            K = len(gk)
            dbins = self._depth_bins(sample, stage, ctx, species, gk, depth_bin_A, standing_wave)
            bins, nb, db = dbins["bins"], dbins["nb"], dbins["db"]
            for s in species:
                bins.setdefault(s, {"W": np.zeros(nb), "dep": dbins["centres"].copy(),
                                    "S": np.zeros((max(K, 1), nb, 2)), "n": 0})
            t_bins = _time.time() - t0

            # ---- directions (pixel-grid supersampling) ---------------------
            Ny, Nz = detector.shape
            mp = np.asarray(detector.pixel_coordinates, dtype=np.float64)
            centre = (k_hat * 0.5 * (s_min_A + s_max_A) if far_field_centre is None
                      else np.asarray(far_field_centre, dtype=np.float64))
            line_mode = isinstance(supersample, str) and supersample.lower() == "lines"
            if line_mode:
                pts, ns = mp, 1
                P = mp.reshape(3, Nz, Ny)
                dPz = (np.gradient(P, axis=1) if Nz > 1 else np.zeros_like(P)).reshape(3, -1)
                dPy = (np.gradient(P, axis=2) if Ny > 1 else np.zeros_like(P)).reshape(3, -1)

                def _unit(p):
                    v = p - centre[:, None]
                    return v / np.linalg.norm(v, axis=0, keepdims=True)

                u_c = _unit(mp)
                du_y = _unit(mp + 0.5 * dPy) - _unit(mp - 0.5 * dPy)
                du_z = _unit(mp + 0.5 * dPz) - _unit(mp - 0.5 * dPz)
            else:
                pts, Ny, Nz, ns = self._detector_points(detector, supersample)

            out = {}
            info = {"sigma_a_A2": sig_a, "n_bins": nb, "depth_bin_A": db,
                    "faces": [ctx["face"]], "lines": [], "t_pass1_s": ctx["t_pass1_s"],
                    "t_bins_s": t_bins,
                    "excitation_sum": {s: float(bins[s]["W"].sum()) for s in species},
                    "n_emitters": {s: int(bins[s]["n"]) for s in species},
                    "depth_weights": {s: (bins[s]["dep"], bins[s]["W"]) for s in species}}
            for line in lines:
                t_l = _time.time()
                s = str(line["species"])
                E_l = float(line["energy_eV"])
                name = str(line.get("name", f"{s} {E_l:.0f} eV"))
                sig_l = (float(line["cross_section_A2"]) if "cross_section_A2" in line
                         else float(line["yield"]) * sig_a[s])
                chi0_l, chig_l = self._averaged_chi(sample, stage, s_min_A, s_max_A, gk,
                                                    kernel_radius, periodic, energy_eV=E_l,
                                                    cache=ctx["cache"])
                spec = {"chi0": chi0_l, "energy_eV": E_l, "fresnel": fresnel,
                        "kossel_window": kossel_window, "far_field_centre": centre}
                Bn = bins[s]
                n_near = 0
                if not line_mode:
                    vals, n_branch = self._exit_sum(sample, stage, ctx, pts, spec, Bn["dep"], Bn["W"],
                                                    Bn["S"], gk, chig_l, batch_directions, ranks=kossel_ranks)
                    I = vals.reshape(-1, ns * ns).mean(axis=1)
                else:
                    # centre: I_0 + sum_r (I_r - I_0) over the nearest ranks; a Kossel
                    # line F crossing a pixel swaps its centre deviation for its pixel
                    # integral <I_k> - I_0(c), <I_k> of line k alone over the pixel's
                    # trapezoid distribution of f = r.g' - lambda |g'|^2 / 2
                    lam_l = float(self._hq * self._c / E_l) * 1e10
                    k_l = 2.0 * np.pi / lam_l
                    npx = mp.shape[1]
                    g0 = np.abs(n0 @ u_c)
                    gmin = max(1e-3, 3.0 * float(np.sqrt(abs(chi0_l))))
                    nu = -np.sign(n0 @ u_c)[None, :] * n0[:, None]
                    P = self._exit_sum(sample, stage, ctx, mp, spec, Bn["dep"], Bn["W"], Bn["S"], gk, chig_l,
                                       batch_directions, ranks=kossel_ranks, parts=True)
                    I0c, kr, n_branch = P["I0"], P["kidx"], P["n_on"]
                    dev_c = P["I_r"] - I0c[None, :]
                    del P
                    near = np.zeros(npx, dtype=bool)
                    acc = np.zeros(npx, dtype=np.float64)
                    n_f = np.zeros(npx, dtype=np.float64)
                    own = np.zeros(kr.shape, dtype=bool)
                    n_core = max(2, line_samples // 2)
                    n_side = max(1, (line_samples - n_core) // 2)
                    for kk, (g, (cg, cmg)) in enumerate(zip(gk, chig_l)):
                        if lam_l * np.linalg.norm(g) / 2.0 >= 1.0 or abs(cg * cmg) == 0.0:
                            continue
                        f0 = g @ u_c - lam_l * (g @ g) / 2.0
                        a_, b_ = g @ du_y, g @ du_z
                        gg = np.sum((-k_l * u_c + 2.0 * np.pi * g[:, None]) * nu, axis=0) / k_l
                        hw = np.sqrt(abs(cg * cmg)) * np.sqrt(np.abs(gg) / np.maximum(g0, 1e-6)) / lam_l
                        T = 0.5 * (np.abs(a_) + np.abs(b_))
                        # the branch holds for |f| < fcut (gamma_h condition, checked per
                        # direction in _exit_sum); its tail steps there by ~|chi_g| / alpha_c
                        fcut = np.maximum(gg * gg / 9.0 - abs(chi0_l), 0.0) / (2.0 * lam_l)
                        step = np.sqrt(abs(cg * cmg)) / np.maximum(2.0 * lam_l * fcut, 1e-300)
                        hit = ((np.abs(f0) < T + line_margin * hw)
                               | ((np.abs(np.abs(f0) - fcut) < T) & (step > line_step_tol)))
                        # validity on the line (alpha = 0)
                        idx = np.nonzero(hit & (T > 0.0) & (g0 > gmin) & (np.abs(gg) > gmin)
                                         & (gg * gg > 9.0 * abs(chi0_l)))[0]
                        if idx.size == 0:
                            continue
                        near[idx] = True
                        f0, a_, b_, hw, T, fc = f0[idx], a_[idx], b_[idx], hw[idx], T[idx], fcut[idx]
                        A_, B_ = np.abs(a_), np.abs(b_)
                        # composite midpoint rule: [-T, s0], [s0, c0], [c0, c1] (line core),
                        # [c1, s1], [s1, T]; s0, s1 the branch stops (mid-side if outside)
                        c0 = np.clip(-f0 - line_margin * hw, -T, T)
                        c1 = np.clip(-f0 + line_margin * hw, -T, T)
                        s0 = np.where(-f0 - fc > -T, np.clip(-f0 - fc, -T, c0), 0.5 * (c0 - T))
                        s1 = np.where(-f0 + fc < T, np.clip(-f0 + fc, c1, T), 0.5 * (c1 + T))
                        n_half = max(1, n_side // 2)
                        segs = [(-T, s0, n_half), (s0, c0, n_half), (c0, c1, n_core), (c1, s1, n_half),
                                (s1, T, n_half)]
                        tau, wid = [], []
                        for lo_s, hi_s, n_s in segs:
                            v = (np.arange(n_s) + 0.5) / n_s
                            tau.append(lo_s[:, None] + (hi_s - lo_s)[:, None] * v[None, :])
                            wid.append(np.repeat(((hi_s - lo_s) / n_s)[:, None], n_s, axis=1))
                        tau, wid = np.concatenate(tau, axis=1), np.concatenate(wid, axis=1)
                        Lg = np.maximum(A_, B_)[:, None]
                        Sm = np.minimum(A_, B_)[:, None]
                        at = np.abs(tau)
                        flat = at <= 0.5 * (Lg - Sm)
                        ramp = ((0.5 * (Lg + Sm) - at) / np.maximum(Lg * Sm, 1e-300)).clip(0.0, None)
                        p = np.where(flat, 1.0 / np.maximum(Lg, 1e-300), ramp)
                        w = p * wid
                        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
                        den = (a_ * a_ + b_ * b_)[:, None]
                        oy, oz = tau * a_[:, None] / den, tau * b_[:, None] / den
                        pp = (mp[:, idx, None] + oy[None] * dPy[:, idx, None]
                              + oz[None] * dPz[:, idx, None]).reshape(3, -1)
                        v, nb_on = self._exit_sum(sample, stage, ctx, pp, spec, Bn["dep"], Bn["W"],
                                                  Bn["S"][[kk]], [gk[kk]], [chig_l[kk]], batch_directions)
                        n_branch += nb_on
                        acc[idx] += np.sum(v.reshape(idx.size, -1) * w, axis=1)
                        n_f[idx] += 1.0
                        own[:, idx] |= kr[:, idx] == kk
                    n_near = int(near.sum())
                    # a crossing line outside the ranks adds its integral as well
                    I = I0c + np.sum(np.where(own, 0.0, dev_c), axis=0) + acc - n_f * I0c
                out[name] = (I * (sig_l / (4.0 * np.pi)) * 1e-20).reshape(Nz, Ny)
                info["lines"].append({"name": name, "species": s, "energy_eV": E_l,
                                      "cross_section_A2": sig_l, "chi0": chi0_l,
                                      "chi_g": chig_l, "n_branch_dirs": n_branch,
                                      "kossel_ranks": int(kossel_ranks),
                                      "n_line_pixels": n_near, "t_s": _time.time() - t_l})
                cp.get_default_memory_pool().free_all_blocks()
            out["info"] = info
            return out
        finally:
            if ctx["own_cache"]:
                self.release_pass1_cache(ctx["cache"])

    # -------------------------------------------------------------------------
    # Lattice dynamics: Born-von Karman model of a monatomic fcc / bcc crystal,
    # axially symmetric force constants (radial alpha, tangential beta) on the
    # first two neighbour shells.
    # -------------------------------------------------------------------------
    _AMU_KG = 1.66053906660e-27
    _HBAR = 1.054571817e-34
    _KB = 1.380649e-23

    @staticmethod
    def _bvk_shells(lattice, M_conv):
        """First and second neighbour vectors (A) of a monatomic fcc / bcc lattice; M_conv rows a1, a2, a3."""
        import itertools
        M = np.asarray(M_conv, dtype=np.float64)
        cand = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.float64)
        srt = np.sort(np.abs(cand), axis=1)
        lat = str(lattice).lower()
        if lat == "fcc":
            s1 = 0.5 * cand[np.all(srt == (0, 1, 1), axis=1)]
        elif lat == "bcc":
            s1 = 0.5 * cand[np.all(srt == (1, 1, 1), axis=1)]
        else:
            raise ValueError(f"lattice {lattice!r}: 'fcc' or 'bcc'")
        s2 = cand[np.all(srt == (0, 0, 1), axis=1)]
        return [s1 @ M, s2 @ M]

    @staticmethod
    def _bvk_dynamical(q, shells, fc, mass_kg):
        """D(q) (N, 3, 3) in s^-2: sum_shell sum_d [(alpha-beta) d^d^ + beta I](1 - cos q.d) / m; q in 1/A."""
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        D = np.zeros((q.shape[0], 3, 3))
        for vecs, (al, be) in zip(shells, fc):
            for d in vecs:
                dh = d / np.linalg.norm(d)
                phi = (al - be) * np.outer(dh, dh) + be * np.eye(3)
                D += (1.0 - np.cos(q @ d))[:, None, None] * phi
        return D / mass_kg

    @classmethod
    def _mode_msd(cls, w, m, T_K, quantum=True):
        """Mean-square amplitude per mode (m^2): hbar/(2 m w) coth(hbar w / 2 kT), or kT/(m w^2)."""
        if quantum:
            x = cls._HBAR * w / (2.0 * cls._KB * T_K)
            return cls._HBAR / (2.0 * m * w) / np.tanh(np.maximum(x, 1e-12))
        return cls._KB * T_K / (m * w * w)

    @classmethod
    def lattice_dynamics_fit(cls, lattice, a_A, mass_amu, C11, C12, C44, zone_boundary_THz=None):
        """
        Force constants [(alpha1, beta1), (alpha2, beta2)] (N/m) fitted to the
        elastic constants (GPa; long-wave sound velocities along [100] and [110])
        and, optionally, zone-boundary frequencies {"X_L", "X_T"} (THz) at
        q = (1, 0, 0) 2 pi / a (X of fcc, H of bcc).
        """
        from scipy.optimize import least_squares
        m = float(mass_amu) * cls._AMU_KG
        lat = str(lattice).lower()
        a = float(a_A)
        shells = cls._bvk_shells(lat, a * np.eye(3))
        rho = m / (a ** 3 * 1e-30 / (4.0 if lat == "fcc" else 2.0))
        eps = 1e-4 * 2.0 * np.pi / a
        tgt = {"100": np.sort([C11, C44, C44]),
               "110": np.sort([0.5 * (C11 + C12) + C44, C44, 0.5 * (C11 - C12)])}
        dirs = {"100": np.array([1.0, 0.0, 0.0]), "110": np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)}
        zb = dict(zone_boundary_THz or {})
        q_zb = 2.0 * np.pi / a * np.array([1.0, 0.0, 0.0])

        def model(x):
            fc = [(x[0], x[1]), (x[2], x[3])]
            c = {k: np.sort(rho * np.linalg.eigvalsh(cls._bvk_dynamical(eps * u, shells, fc, m))[0]
                            / (eps * 1e10) ** 2) / 1e9 for k, u in dirs.items()}
            w2 = np.linalg.eigvalsh(cls._bvk_dynamical(q_zb, shells, fc, m))[0]
            return c, np.sqrt(np.maximum(w2, 0.0)) / (2.0 * np.pi) / 1e12

        def resid(x):
            c, nu = model(x)
            r = [(c[k] - tgt[k]) / tgt[k] for k in tgt]
            r = list(np.concatenate(r))
            if "X_L" in zb:
                r.append((nu[2] - zb["X_L"]) / zb["X_L"])
            if "X_T" in zb:
                r.append((nu[0] - zb["X_T"]) / zb["X_T"])
            return np.array(r)

        x0 = np.array([C44 * 1e9 * a * 1e-10, 0.0, 0.0, 0.0])
        sol = least_squares(resid, x0, x_scale=np.full(4, max(abs(x0[0]), 1.0)))
        c, nu = model(sol.x)
        return {"lattice": lat, "a_A": a, "mass_amu": float(mass_amu),
                "force_constants": [(float(sol.x[0]), float(sol.x[1])), (float(sol.x[2]), float(sol.x[3]))],
                "C_model_GPa": {k: v.tolist() for k, v in c.items()},
                "C_target_GPa": {k: v.tolist() for k, v in tgt.items()},
                "zone_boundary_model_THz": {"X_T": float(nu[0]), "X_L": float(nu[2])},
                "rms_rel_residual": float(np.sqrt(np.mean(sol.fun ** 2)))}

    @classmethod
    def lattice_dynamics_msd(cls, lattice, a_A, mass_amu, force_constants, T_K, quantum=True, n_grid=32):
        """<u_x^2> (A^2) of the force-constant model, Brillouin-zone average on a shifted grid."""
        m = float(mass_amu) * cls._AMU_KG
        shells = cls._bvk_shells(lattice, float(a_A) * np.eye(3))
        g = (np.arange(n_grid) + 0.5) / n_grid * (4.0 * np.pi / float(a_A))
        q = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
        acc = 0.0
        for i in range(0, q.shape[0], 100_000):
            w2, V = np.linalg.eigh(cls._bvk_dynamical(q[i:i + 100_000], shells, force_constants, m))
            A = cls._mode_msd(np.sqrt(np.maximum(w2, 1e-30)), m, T_K, quantum)
            acc += float(np.sum(V[:, 0, :] ** 2 * A))
        return acc / q.shape[0] * 1e20

    @classmethod
    def lattice_dynamics_dispersion(cls, lattice, a_A, mass_amu, force_constants, q_frac):
        """Frequencies (THz, (N, 3) ascending) at q = q_frac 2 pi / a (crystal axes)."""
        m = float(mass_amu) * cls._AMU_KG
        shells = cls._bvk_shells(lattice, float(a_A) * np.eye(3))
        q = 2.0 * np.pi / float(a_A) * np.atleast_2d(np.asarray(q_frac, dtype=np.float64))
        w2 = np.linalg.eigvalsh(cls._bvk_dynamical(q, shells, force_constants, m))
        return np.sqrt(np.maximum(w2, 0.0)) / (2.0 * np.pi) / 1e12

    def _tds_one_phonon(self, Q, real_rows, recip_rows, lattice, shells_lab, fc, m, T_K, quantum,
                        q_floor):
        """sum_s (Q.e_s)^2 <|u_s|^2> (dimensionless; Q (N, 3) 1/A with 2 pi), q = Q - G at least q_floor from G."""
        import itertools
        h = Q @ real_rows.T / (2.0 * np.pi)
        base = np.floor(h)
        best = np.full(Q.shape[0], np.inf)
        G_best = np.zeros_like(Q)
        lat = str(lattice).lower()
        for off in itertools.product((0.0, 1.0), repeat=3):
            hk = base + np.array(off)
            par = np.mod(hk, 2.0)
            ok = (np.all(par == par[:, :1], axis=1) if lat == "fcc"
                  else np.mod(hk.sum(axis=1), 2.0) == 0.0)
            G = 2.0 * np.pi * hk @ recip_rows
            d2 = np.sum((Q - G) ** 2, axis=1)
            upd = ok & (d2 < best)
            best[upd] = d2[upd]
            G_best[upd] = G[upd]
        q = Q - G_best
        qn = np.linalg.norm(q, axis=1)
        small = qn < q_floor
        if small.any():
            dirn = np.where(qn[small, None] > 0, q[small] / np.maximum(qn[small, None], 1e-300),
                            np.array([1.0, 0.0, 0.0]))
            q[small] = q_floor * dirn
        w2, V = np.linalg.eigh(self._bvk_dynamical(q, shells_lab, fc, m))
        A = self._mode_msd(np.sqrt(np.maximum(w2, 1e-30)), m, T_K, quantum) * 1e20
        proj = np.einsum("ni,nis->ns", Q, V)
        return np.sum(proj * proj * A, axis=1)

    @staticmethod
    def _edge_energies_eV(symbol):
        """Absorption edges K, L1-L3, M1-M5 (eV, xraylib); empty without xraylib."""
        key = ("edges", str(symbol))
        v = beam._DB_CACHE.get(key)
        if v is None:
            out = []
            try:
                import xraylib
                Z = xraylib.SymbolToAtomicNumber(str(symbol))
                for sh in range(9):
                    try:
                        e = float(xraylib.EdgeEnergy(Z, sh)) * 1e3
                    except Exception:
                        continue
                    if e > 0:
                        out.append(e)
            except Exception:
                pass
            v = np.array(sorted(out), dtype=np.float64)
            beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _anomalous_sharp(energy, symbol, table):
        """
        anomalous_term with sharp absorption edges.  The tables bracket an edge
        by two points up to ~40 eV apart (Cu K: 8978 and 9015 eV), and linear
        interpolation turns the f'' step into a ramp.  Inside such an interval
        (f'' rising by > 30 %) f'' is extrapolated from the neighbouring interval
        on the energy's side of the edge (xraylib edge energy; without one, the
        lower point).  f' stays interpolated (continuous).
        """
        val = complex(beam.anomalous_term(energy, table))
        E = table[:, 0].astype(np.float64)
        f2 = table[:, 2].astype(np.float64)
        i = int(np.searchsorted(E, energy))
        if i < 2 or i > len(E) - 2 or not f2[i] > 1.3 * f2[i - 1]:
            return val
        ed = beam._edge_energies_eV(symbol)
        ed = ed[(ed >= E[i - 1]) & (ed <= E[i])]
        e_edge = float(ed[0]) if ed.size else float(E[i - 1])
        j0, j1 = (i - 2, i - 1) if energy < e_edge else (i, i + 1)
        f2e = f2[j0] + (f2[j1] - f2[j0]) * (float(energy) - E[j0]) / (E[j1] - E[j0])
        return complex(val.real, -max(f2e, 0.0))

    def _species_factors(self, species, Q_perA, energy_eV):
        """f0(Q) + f' - i f'' per species (Q with 2 pi, 1/A), sharp edges (_anomalous_sharp)."""
        db_f0 = self.parse_f0_db_all('f0_WaasKirf.dat')
        db_f1f2 = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')
        s2 = (np.asarray(Q_perA, dtype=np.float64) / (4.0 * np.pi)) ** 2
        out = {}
        for s in species:
            p = db_f0.get(s)
            f0 = 0.0 if p is None else p[5] + sum(p[i] * np.exp(-p[6 + i] * s2) for i in range(5))
            an = self._anomalous_sharp(float(energy_eV), s, db_f1f2[s]) if s in db_f1f2 else 0j
            out[s] = f0 + an
        return out

    def scattering_tds_analytic(self, sample, detector, stage, crystal, lattice, mass_amu,
                                C11=None, C12=None, C44=None, zone_boundary_THz=None,
                                force_constants=None, T_K=295.0, quantum=True, multiphonon=True,
                                polarization=None, pass1_cache=None, faces="auto", depth_bin_A=10.0,
                                q_floor_perA=1e-3, supersample=1, far_field_centre=None,
                                batch_directions=500_000, info=None, **kwargs):
        """
        Thermal diffuse scattering of the averaged crystal from lattice dynamics,
        per pixel (m^2/sr, the units of |psi|^2), without the atoms' positions.

        Per atom, one phonon:
            r_e^2 |f|^2 e^{-2M} sum_s (Q.e_s)^2 hbar/(2 m w_s) coth(hbar w_s / 2kT)
        with w_s, e_s of the Born-von Karman model at q = Q - G (G the nearest
        reflection, |q| >= q_floor_perA); multiphonon adds the incoherent
        approximation r_e^2 <|f|^2> [1 - e^{-2M}(1 + 2M)].  2M = Q^2 <u_x^2> of
        the same model (quantum or classical occupation).  f: f0(Q) + f' - i f''
        at the beam energy, concentration-mean for several species (virtual
        crystal, one mass).  Times the pass-1 excitation of the atoms per depth,
        absorbed on the way out (exit wave of the averaged crystal at the beam
        energy, no Kossel branch) and the polarization factor.

        Args:
            crystal: Crystal (lattice_matrix_conventional, rotated); the stage
                rotation is applied.
            lattice: "fcc" or "bcc" (monatomic Bravais lattice).
            mass_amu: atomic (or mean) mass.
            C11, C12, C44 (GPa), zone_boundary_THz ({"X_L", "X_T"}): fitted by
                lattice_dynamics_fit; or force_constants [(alpha1, beta1),
                (alpha2, beta2)] in N/m.
            polarization: None (factor 1, as the kernels without
                apply_polarization), "unpolarized" or "beam".
            info (dict): filled with the model, <u_x^2> and timings.
            **kwargs: pass-1 arguments when no filled pass1_cache is given.
        """
        import time as _time
        ctx = self._pass1_context(sample, detector, stage, pass1_cache, faces, kwargs)
        t0 = _time.time()
        try:
            real_rows = np.asarray(crystal.lattice_matrix_conventional, dtype=np.float64) @ ctx["R"].T
            V = float(abs(np.linalg.det(real_rows)))
            recip_rows = np.array([np.cross(real_rows[(i + 1) % 3], real_rows[(i + 2) % 3]) / V
                                   for i in range(3)])
            a_A = float(np.linalg.norm(real_rows[0]))
            fit = None
            if force_constants is None:
                fit = self.lattice_dynamics_fit(lattice, a_A, mass_amu, C11, C12, C44, zone_boundary_THz)
                fc = fit["force_constants"]
            else:
                fc = [tuple(float(v) for v in f) for f in force_constants]
            m = float(mass_amu) * self._AMU_KG
            ux2 = self.lattice_dynamics_msd(lattice, a_A, mass_amu, fc, T_K, quantum)
            shells_lab = self._bvk_shells(lattice, real_rows)
            dbins = self._depth_bins(sample, stage, ctx, None, None, depth_bin_A, True)
            bins = dbins["bins"]
            W = sum(b["W"] for b in bins.values())
            dep = np.where(W > 0, sum(b["W"] * b["dep"] for b in bins.values()) / np.where(W > 0, W, 1.0),
                           dbins["centres"])
            n_tot = float(sum(b["n"] for b in bins.values()))
            frac = {s: b["n"] / n_tot for s, b in bins.items()}

            pts, Ny, Nz, ns = self._detector_points(detector, supersample)
            centre = (ctx["k_hat"] * 0.5 * (ctx["s_min_A"] + ctx["s_max_A"]) if far_field_centre is None
                      else np.asarray(far_field_centre, dtype=np.float64))
            rel = pts - centre[:, None]
            r_hat = rel / np.linalg.norm(rel, axis=0, keepdims=True)
            k = 2.0 * np.pi / (float(self._wavelength) * 1e10)
            Qv = (k * (r_hat - ctx["k_hat"][:, None])).T
            Qm = np.linalg.norm(Qv, axis=1)
            ff = self._species_factors(list(frac), Qm, self._energy)
            f_mean = sum(frac[s] * ff[s] for s in frac)
            f2_mean = sum(frac[s] * np.abs(ff[s]) ** 2 for s in frac)
            two_M = Qm * Qm * ux2
            one = np.zeros(Qm.size)
            for i in range(0, Qm.size, 500_000):
                sl = slice(i, i + 500_000)
                one[sl] = self._tds_one_phonon(Qv[sl], real_rows, recip_rows, lattice, shells_lab, fc,
                                               m, T_K, quantum, float(q_floor_perA))
            one *= np.abs(f_mean) ** 2 * np.exp(-two_M)
            multi = (f2_mean * (1.0 - np.exp(-two_M) * (1.0 + two_M)) if multiphonon
                     else np.zeros_like(one))
            pol = self._incoherent_polarization(r_hat, polarization)
            chi0 = self._averaged_chi(sample, stage, ctx["s_min_A"], ctx["s_max_A"], [],
                                      ctx["kernel_radius"], ctx["periodic"], cache=ctx["cache"])[0]
            spec = {"chi0": chi0, "energy_eV": float(self._energy), "fresnel": True,
                    "far_field_centre": centre}
            n_eff, _ = self._exit_sum(sample, stage, ctx, pts, spec, dep, W,
                                      batch_directions=batch_directions)
            r_e_m = 2.81794092e-15
            I = r_e_m ** 2 * (one + multi) * pol * n_eff
            if info is not None:
                info.update({"force_constants_Nm": fc, "fit": fit, "ux2_A2": ux2,
                             "B_A2": 8.0 * np.pi ** 2 * ux2, "n_atoms": n_tot,
                             "one_phonon_mean": float(np.mean(one)), "multiphonon_mean": float(np.mean(multi)),
                             "t_pass1_s": ctx["t_pass1_s"], "t_s": _time.time() - t0})
            return I.reshape(-1, ns * ns).mean(axis=1).reshape(Nz, Ny)
        finally:
            if ctx["own_cache"]:
                self.release_pass1_cache(ctx["cache"])

    @staticmethod
    def _compton_shells(symbol):
        """
        Shells for the Compton impulse approximation (xraylib, Biggs et al.
        profiles): [(electrons, binding eV, p a.u. >= 0, 2 int_0^p J dp per
        electron)].  One unbound shell with the total profile when the shell
        tables are incomplete; [] without xraylib or for an unknown symbol.
        """
        key = ("compton_shells", str(symbol))
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        p = np.linspace(0.0, 100.0, 4001)

        def cum(J):
            F = np.concatenate([[0.0], np.cumsum(0.5 * (J[1:] + J[:-1]) * np.diff(p))])
            return F / F[-1]
        v = []
        try:
            import xraylib
            Z = int(xraylib.SymbolToAtomicNumber(str(symbol)))
        except Exception:
            Z = 0
        if Z > 0:
            try:
                n_tot = 0.0
                for sh in range(31):
                    try:
                        n = float(xraylib.ElectronConfig(Z, sh))
                    except Exception:
                        continue
                    if n <= 0:
                        continue
                    try:
                        U = float(xraylib.EdgeEnergy(Z, sh)) * 1e3
                    except Exception:
                        U = 0.0
                    J = np.array([xraylib.ComptonProfile_Partial(Z, sh, float(x)) for x in p])
                    v.append((n, U, p, cum(J)))
                    n_tot += n
                if abs(n_tot - Z) > 0.5:
                    raise ValueError("incomplete shells")
            except Exception:
                try:
                    J = np.array([xraylib.ComptonProfile(Z, float(x)) for x in p])
                    v = [(float(Z), 0.0, p, cum(J))]
                except Exception:
                    v = []
        beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_node_weights(shells, E, c, nodes, edges=(), dE=2.0):
        """
        Hat weights (len(nodes), len(c)) of the Compton photon energy E' at
        cos 2theta = c, normalised per angle: sum_n w_n T(nodes_n) integrates
        an exit factor T linear in E' between nodes (no interval may span an
        edge).  Impulse approximation per shell (n, U, p, F):
            dN = n dC(p_z) for E' < E - U,
            p_z = 137.036 (E E' (1 - c) - m c^2 (E - E')) / (m c^2 c|q|),
        C the cumulative profile; weight outside the nodes goes to the end
        node.  shells [] -> the free-electron energy E_C.
        """
        mc2 = 510998.95
        c = np.asarray(c, dtype=np.float64).reshape(-1, 1)
        nodes = np.asarray(nodes, dtype=np.float64)
        lo, hi = float(nodes[0]), float(nodes[-1])

        def spread(x):
            x = np.clip(x, lo, hi)
            k = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, nodes.size - 2)
            return k, (x - nodes[k]) / (nodes[k + 1] - nodes[k])
        if not shells:
            Ec = E / (1.0 + E / mc2 * (1.0 - c[:, 0]))
            k, f = spread(Ec)
            H = np.zeros((nodes.size, c.shape[0]))
            j = np.arange(c.shape[0])
            H[k, j] += 1.0 - f
            H[k + 1, j] += f
            return H

        def pz(Ep):
            q = np.sqrt(np.maximum(E * E + Ep * Ep - 2.0 * E * Ep * c, 1e-12))
            return 137.036 * (E * Ep * (1.0 - c) - mc2 * (E - Ep)) / (mc2 * q)
        b = np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / dE)) + 1))
        ed = np.asarray([e for e in edges if lo + 1.0 < e < hi - 1.0], dtype=np.float64)
        if ed.size:
            b = np.unique(np.concatenate([b[np.min(np.abs(b[:, None] - ed[None, :]), axis=1) > 0.5],
                                          ed, [lo, hi]]))
        P = pz(b[None, :])
        cdf = np.zeros_like(P)
        tot = np.zeros(c.shape[0])
        for n, U, pg, F in shells:
            if U >= E:
                continue
            pm = pz(np.full((1, 1), E - U))

            def C(x):
                return 0.5 + 0.5 * np.sign(x) * np.interp(np.abs(x), pg, F)
            cdf += n * C(np.minimum(P, pm))
            tot += n * C(pm[:, 0])
        cdf = np.maximum.accumulate(cdf, axis=1)
        k, f = spread(0.5 * (b[1:] + b[:-1]))
        A = np.zeros((b.size - 1, nodes.size))
        r = np.arange(b.size - 1)
        A[r, k] += 1.0 - f
        A[r, k + 1] += f
        H = (np.diff(cdf, axis=1) @ A).T
        H[0] += cdf[:, 0]
        H[-1] += np.maximum(tot - cdf[:, -1], 0.0)
        return H / np.maximum(tot, 1e-300)[None, :]

    @staticmethod
    def _compton_nodes(E, c_min, edges, step, p_cut=40.0):
        """
        Energy nodes for the Compton exit factor: [E_lo, E] (E_lo: p_z = -p_cut
        a.u. at cos 2theta = c_min), a node pair 1e-3 eV around each edge
        inside, spacing <= step * E.
        """
        mc2 = 510998.95
        Et = np.linspace(0.05 * E, E, 20001)
        q = np.sqrt(np.maximum(E * E + Et * Et - 2.0 * E * Et * c_min, 1e-12))
        pzt = 137.036 * (E * Et * (1.0 - c_min) - mc2 * (E - Et)) / (mc2 * q)
        lo = float(Et[int(np.argmax(pzt > -p_cut))])
        ed = sorted(float(e) for e in edges if lo + 1.0 < e < E - 1.0)
        anchors = [(lo, lo)] + [(e - 1e-3, e + 1e-3) for e in ed] + [(E, E)]
        out = []
        for (_, a), (b, _) in zip(anchors[:-1], anchors[1:]):
            out.extend(np.linspace(a, b, max(1, int(np.ceil((b - a) / (step * E)))) + 1))
        return np.unique(np.asarray(out))

    # -------------------------------------------------------------------------
    # Incoherent (Compton) scattering of atoms in condensed matter.  Per species
    # the total incoherent function is Hubbell's S(x, Z) (Waller-Hartree,
    # Hartree-Fock orbitals; xraylib), split into shells by a radial Kohn-Sham
    # (LDA) atom; in metals the conduction electrons are the electron gas at the
    # local valence density (Gori-Giorgi, Sacchetti & Bachelet, PRB 61, 7353
    # (2000)).  Off-diagonal functions of the standing-wave cross terms,
    # impulse-approximation spectra, Klein-Nishina factors for any polarization.
    # Hartree atomic units inside (bohr, Ha); q in 1/A and energies in eV at the
    # interfaces.
    # -------------------------------------------------------------------------
    _CPT_BOHR_A = 0.529177210903
    _CPT_HARTREE_EV = 27.211386245988
    _CPT_ALPHA = 7.2973525693e-3
    _CPT_MC2_EV = 510998.95
    _CPT_RE_M = 2.8179403262e-15
    # xraylib shell index -> (n, l); j-subshells of one (n, l) are summed
    _CPT_XRL_NL = {0: (1, 0), 1: (2, 0), 2: (2, 1), 3: (2, 1), 4: (3, 0), 5: (3, 1), 6: (3, 1), 7: (3, 2),
                   8: (3, 2), 9: (4, 0), 10: (4, 1), 11: (4, 1), 12: (4, 2), 13: (4, 2), 14: (4, 3), 15: (4, 3),
                   16: (5, 0), 17: (5, 1), 18: (5, 1), 19: (5, 2), 20: (5, 2), 21: (5, 3), 22: (5, 3),
                   23: (6, 0), 24: (6, 1), 25: (6, 1), 26: (6, 2), 27: (6, 2), 28: (7, 0), 29: (7, 1), 30: (7, 1)}
    # metallic as elemental solids or in metallic alloys: conduction electrons as an electron gas
    _CPT_METALS = frozenset((
        "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga",
        "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce",
        "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir",
        "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Th", "U", "Pu"))
    # electron-gas S(k) of Gori-Giorgi, Sacchetti & Bachelet (2000): fitted constants; high-density A, B
    # (Ha), B split into the direct (ring) and second-order exchange parts
    _CPT_GSB_ALPHA = (9.0 * math.pi / 4.0) ** (1.0 / 3.0)
    _CPT_GSB_A = (1.0 - math.log(2.0)) / math.pi ** 2
    _CPT_GSB_B = -0.0469205
    _CPT_GSB_BX2 = math.log(2.0) / 6.0 - 3.0 * 1.2020569031595942 / (4.0 * math.pi ** 2)
    _CPT_GSB_UD = {"a": 0.838, "k3": 0.141, "b1": 3.27, "lam": (-78.0, 216.0, -140.0), "gam": (28.0, -124.0, 55.0)}
    _CPT_GSB_UU = {"a": 1.32, "p3": 0.015, "b1": 3.47, "lam": (98.0, -295.0, 170.0), "gam": (-36.0, 74.0, -13.0)}

    @staticmethod
    def _compton_pw92(rs):
        """Correlation energy per electron (Ha) of the unpolarized gas and d/d rs (Perdew & Wang 1992)."""
        rs = np.asarray(rs, dtype=np.float64)
        A, a1, b1, b2, b3, b4 = 0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
        s = np.sqrt(rs)
        den = 2.0 * A * (b1 * s + b2 * rs + b3 * rs * s + b4 * rs * rs)
        L = np.log1p(1.0 / den)
        dden = 2.0 * A * (0.5 * b1 / s + b2 + 1.5 * b3 * s + 2.0 * b4 * rs)
        return (-2.0 * A * (1.0 + a1 * rs) * L,
                -2.0 * A * a1 * L + 2.0 * A * (1.0 + a1 * rs) * dden / (den * den + den))

    @staticmethod
    def _compton_vwn5(rs):
        """Correlation energy per electron (Ha) of the unpolarized gas and d/d rs (Vosko, Wilk & Nusair 5)."""
        rs = np.asarray(rs, dtype=np.float64)
        A, x0, b, c = 0.0310907, -0.10498, 3.72744, 12.9352
        Q = math.sqrt(4.0 * c - b * b)
        x = np.sqrt(rs)
        X = x * x + b * x + c
        X0 = x0 * x0 + b * x0 + c
        at = np.arctan(Q / (2.0 * x + b))
        ec = A * (np.log(x * x / X) + 2.0 * b / Q * at
                  - b * x0 / X0 * (np.log((x - x0) ** 2 / X) + 2.0 * (b + 2.0 * x0) / Q * at))
        dat = -2.0 * Q / (Q * Q + (2.0 * x + b) ** 2)
        dX = (2.0 * x + b) / X
        dex = A * (2.0 / x - dX + 2.0 * b / Q * dat
                   - b * x0 / X0 * (2.0 / (x - x0) - dX + 2.0 * (b + 2.0 * x0) / Q * dat))
        return ec, dex / (2.0 * x)

    @staticmethod
    def _compton_lda_xc(n, xc="pw92", rel=False, c=None):
        """(eps_xc, v_xc) in Ha of the unpolarized LDA at density n (bohr^-3); 0 where n <= 1e-30; rel: exchange
        times the MacDonald-Vosko factors (_compton_mv) at the speed of light c (a.u.; default _CPT_C)."""
        n = np.asarray(n, dtype=np.float64)
        ok = n > 1e-30
        eps = np.zeros_like(n)
        v = np.zeros_like(n)
        nn = n[ok]
        rs = (3.0 / (4.0 * np.pi * nn)) ** (1.0 / 3.0)
        ex = -0.75 * (3.0 * nn / np.pi) ** (1.0 / 3.0)
        vx = (4.0 / 3.0) * ex
        if rel:
            phi, psi = beam._compton_mv(nn, c)
            ex, vx = ex * phi, vx * psi
        ec, dec = (beam._compton_vwn5 if xc == "vwn5" else beam._compton_pw92)(rs)
        eps[ok] = ex + ec
        v[ok] = vx + ec - rs / 3.0 * dec
        return eps, v

    @staticmethod
    def _compton_numerov():
        """Numerov recursion y'' = g y on a uniform grid (numba-compiled once per process when available)."""
        f = beam._DB_CACHE.get("cpt_numerov")
        if f is not None:
            return f

        def numerov(g, h, y0, y1, i0, i1, step):
            y = np.zeros(g.size)
            y[i0] = y0
            y[i0 + step] = y1
            c = h * h / 12.0
            i = i0 + step
            while (i - i1) * step < 0:
                ip, im = i + step, i - step
                y[ip] = (2.0 * y[i] * (1.0 + 5.0 * c * g[i]) - y[im] * (1.0 - c * g[im])) / (1.0 - c * g[ip])
                i = ip
            return y
        try:
            import numba
            f = numba.njit(cache=False)(numerov)
        except Exception:
            f = numerov
        beam._DB_CACHE["cpt_numerov"] = f
        return f

    @staticmethod
    def _compton_shoot(V, r, h, l, eps):
        """
        Radial equation on x = ln r, y = u / sqrt(r):  y'' = g y,  g = 2 r^2 (V - eps) + (l + 1/2)^2.
        Outward and inward Numerov solutions matched at the outer turning point: (y with
        int r^2 y^2 dx = 1, nodes, Cooley energy correction); y None without an allowed region.
        """
        g = 2.0 * r * r * (V - eps) + (l + 0.5) ** 2
        neg = np.nonzero(g < 0.0)[0]
        N = r.size
        if neg.size == 0:
            return None, -1, None
        c = int(min(max(neg[-1], 4), N - 6))
        cum = np.cumsum(np.sqrt(np.maximum(g[c:], 0.0))) * h     # practical infinity: e^-75
        ii = np.nonzero(cum > 75.0)[0]
        i_inf = max(min(N - 1, c + (int(ii[0]) if ii.size else N - 1 - c)), c + 4)
        num = beam._compton_numerov()
        yo = num(g, h, r[0] ** (l + 0.5), r[1] ** (l + 0.5), 0, c + 1, 1)
        yi = num(g, h, 0.0, 1e-30, i_inf, c - 1, -1)
        if yi[c] == 0.0 or not np.isfinite(yi[c]) or not np.isfinite(yo[c]):
            return None, -1, None
        yi = yi * (yo[c] / yi[c])
        y = np.zeros(N)
        y[:c + 1] = yo[:c + 1]
        y[c + 1:i_inf + 1] = yi[c + 1:i_inf + 1]
        sg = np.sign(y[:i_inf])
        sg = sg[sg != 0]
        nodes = int(np.count_nonzero(sg[1:] != sg[:-1]))
        norm = float(np.sum(r * r * y * y) * h)
        if not np.isfinite(norm) or norm <= 0:
            return None, nodes, None
        de = y[c] * ((yo[c + 1] - yo[c - 1]) - (yi[c + 1] - yi[c - 1])) / (2.0 * h) / (2.0 * norm)
        return y / math.sqrt(norm), nodes, de

    @staticmethod
    def _compton_solve_radial(V, r, h, n, l, eps_guess=None, tol=1e-11, max_iter=200):
        """Bound state (n, l) in the potential V(r) (Ha): (eps, y), bisection on the node count + Cooley steps."""
        n_nodes = n - l - 1
        lo = float(np.min(V + (l + 0.5) ** 2 / (2.0 * r * r))) - 1e-6
        hi = 0.0
        e = float(eps_guess) if eps_guess is not None and lo < eps_guess < hi else 0.5 * (lo + hi)
        y = None
        for _ in range(max_iter):
            y, nodes, de = beam._compton_shoot(V, r, h, l, e)
            if y is None or nodes < n_nodes:
                lo = e
                e = 0.5 * (lo + hi)
                continue
            if nodes > n_nodes:
                hi = e
                e = 0.5 * (lo + hi)
                continue
            if de > 0:
                lo = max(lo, e)
            else:
                hi = min(hi, e)
            e_new = e + de
            if not (lo < e_new < hi):
                e_new = 0.5 * (lo + hi)
            if abs(e_new - e) < tol * max(1.0, abs(e)):
                e = e_new
                y, nodes, de = beam._compton_shoot(V, r, h, l, e)
                break
            e = e_new
        return e, y

    @staticmethod
    def _compton_configuration(Z):
        """Ground-state (n, l, occupation) shells from xraylib (j-subshells summed, rounding moved to the last)."""
        import xraylib
        acc = {}
        for sh, nl in beam._CPT_XRL_NL.items():
            try:
                o = float(xraylib.ElectronConfig(int(Z), sh))
            except Exception:
                continue
            if o > 0:
                acc[nl] = acc.get(nl, 0.0) + o
        shells = sorted(((n, l, o) for (n, l), o in acc.items()), key=lambda t: (t[0], t[1]))
        tot = sum(o for _, _, o in shells)
        if abs(tot - Z) > 1e-3:
            raise ValueError(f"xraylib configuration of Z = {Z} holds {tot} electrons")
        if tot != Z:
            n_, l_, o = shells[-1]
            shells[-1] = (n_, l_, o + (Z - tot))
        return shells

    @staticmethod
    def _compton_slater_zeff(shells):
        """Slater's-rules effective charges per (n, l) (initial density of the self-consistent atom only)."""
        order = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3), (5, 0), (5, 1),
                 (5, 2), (5, 3), (6, 0), (6, 1), (6, 2), (7, 0), (7, 1)]

        def group(n_, l_):
            return (n_, "sp") if l_ <= 1 else (n_, l_)
        Z = sum(o for _, _, o in shells)
        occ = {(n_, l_): o for n_, l_, o in shells}
        out = {}
        for n_, l_, o in shells:
            G = group(n_, l_)
            S = 0.0
            for (m_, k_), p in occ.items():
                if group(m_, k_) == G:
                    S += (p - (1 if (m_, k_) == (n_, l_) else 0)) * (0.30 if n_ == 1 else 0.35)
                elif order.index((m_, k_)) < order.index((n_, l_)):
                    S += p * ((0.85 if m_ == n_ - 1 else 1.0) if l_ <= 1 else 1.0)
            out[(n_, l_)] = max(1.0, Z - S)
        return out

    @staticmethod
    def _compton_atom(Z, xc="pw92", coulomb=False, shells=None, n_grid=8000, r_min=1e-6, r_max=60.0, tol=1e-8,
                      max_scf=400, mix=0.3):
        """
        Radial atom on a logarithmic grid (spherical, average-of-configuration occupations).
        coulomb False: self-consistent nonrelativistic LDA (xc "pw92" or "vwn5"), the xraylib configuration.
        coulomb True: one-electron orbitals of the bare nucleus -Z/r (hydrogen-like, exact references),
        shells [(n, l, occupation)] required.
        Returns dict key, Z, r (bohr), h, shells [{n, l, occ, eps (Ha), P (int P^2 dr = 1)}], n (bohr^-3),
        E_total (Ha), iterations, converged.  Cached.
        """
        Z = int(Z)
        sh_in = tuple((int(a), int(b), float(c)) for a, b, c in shells) if shells is not None else None
        key = ("cpt_atom", Z, str(xc), bool(coulomb), sh_in, int(n_grid), float(r_min), float(r_max))
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        shl = list(sh_in) if sh_in is not None else beam._compton_configuration(Z)
        x = np.linspace(math.log(r_min), math.log(r_max), int(n_grid))
        h = float(x[1] - x[0])
        r = np.exp(x)
        if coulomb:
            V = -Z / r
            orbs = []
            for n_, l_, o in shl:
                e, y = beam._compton_solve_radial(V, r, h, n_, l_)
                orbs.append((n_, l_, o, e, np.sqrt(r) * y))
            n_d = sum(o * u * u for _, _, o, _, u in orbs) / (4.0 * np.pi * r * r)
            out = {"key": key, "Z": Z, "r": r, "h": h,
                   "shells": [{"n": a, "l": b, "occ": c, "eps": e, "P": u} for a, b, c, e, u in orbs],
                   "n": n_d, "E_total": float(sum(c * e for _, _, c, e, _ in orbs)), "iterations": 0,
                   "converged": True}
            beam._DB_CACHE[key] = out
            return out
        zeff = beam._compton_slater_zeff(shl)
        n_d = np.zeros_like(r)
        for n_, l_, o in shl:
            zeta = zeff[(n_, l_)] / n_
            lnP2 = (2 * n_) * np.log(r) - 2.0 * zeta * r + (2 * n_ + 1) * math.log(2.0 * zeta) - math.lgamma(2 * n_ + 1)
            n_d += o * np.exp(lnP2) / (4.0 * np.pi * r * r)

        def potential(nd):
            qin = 4.0 * np.pi * np.concatenate([[0.0], np.cumsum(0.5 * (nd[1:] * r[1:] ** 3 + nd[:-1] * r[:-1] ** 3) * h)])
            t = nd * r * r
            qout = 4.0 * np.pi * np.concatenate([np.cumsum((0.5 * (t[1:] + t[:-1]) * h)[::-1])[::-1], [0.0]])
            VH = qin / r + qout
            return -Z / r + VH + beam._compton_lda_xc(nd, xc)[1], VH

        V, _ = potential(n_d)
        eps = {}
        conv = False
        it = 0
        orbs = []
        for it in range(1, int(max_scf) + 1):
            nd_new = np.zeros_like(r)
            orbs = []
            for n_, l_, o in shl:
                e, y = beam._compton_solve_radial(V, r, h, n_, l_, eps.get((n_, l_)))
                eps[(n_, l_)] = e
                u = np.sqrt(r) * y
                orbs.append((n_, l_, o, e, u))
                nd_new += o * u * u / (4.0 * np.pi * r * r)
            V_new, _ = potential(nd_new)
            n_d = nd_new
            if np.max(np.abs((V_new - V) * r)) < tol:
                V = V_new
                conv = True
                break
            V = V + mix * (V_new - V)
        epsxc, vxc = beam._compton_lda_xc(n_d, xc)
        _, VH = potential(n_d)
        w = 4.0 * np.pi * r ** 3 * h
        E = (sum(o * e for _, _, o, e, _ in orbs) - 0.5 * np.sum(VH * n_d * w) + np.sum((epsxc - vxc) * n_d * w))
        out = {"key": key, "Z": Z, "r": r, "h": h,
               "shells": [{"n": a, "l": b, "occ": c, "eps": e, "P": u} for a, b, c, e, u in orbs],
               "n": n_d, "E_total": float(E), "iterations": it, "converged": conv}
        beam._DB_CACHE[key] = out
        return out

    @staticmethod
    def _compton_w3j000_sq(l1, k, l2):
        """(l1 k l2; 0 0 0)^2."""
        key = ("cpt_w3j", l1, k, l2)
        v = beam._DB_CACHE.get(key)
        if v is None:
            from sympy.physics.wigner import wigner_3j
            v = float(wigner_3j(l1, k, l2, 0, 0, 0)) ** 2
            beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_diag_msum(l, k):
        """sum_m (l k l; -m 0 m)^2."""
        key = ("cpt_w3jm", l, k)
        v = beam._DB_CACHE.get(key)
        if v is None:
            from sympy.physics.wigner import wigner_3j
            v = float(sum(float(wigner_3j(l, k, l, -m, 0, m)) ** 2 for m in range(-l, l + 1)))
            beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_ks(l1, l2):
        return [k for k in range(abs(l1 - l2), l1 + l2 + 1) if (l1 + k + l2) % 2 == 0]

    @staticmethod
    def _compton_radial_integrals(atom, q_max_perA=60.0, dq_perA=0.02, sub=2):
        """R[(a, b, k)](q) = int P_a P_b j_k(q r) dr on q (1/A), a <= b in shell order.  Cached per atom."""
        from scipy.special import spherical_jn
        key = ("cpt_R", atom["key"], float(q_max_perA), float(dq_perA), int(sub))
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        r = atom["r"][::sub]
        w = r * atom["h"] * sub
        sh = atom["shells"]
        P = np.array([s["P"][::sub] for s in sh])
        q_A = np.arange(0.0, q_max_perA + 0.5 * dq_perA, dq_perA)
        q_b = q_A * beam._CPT_BOHR_A
        pairs = [(a, b) for a in range(len(sh)) for b in range(a, len(sh))]
        R = {}
        for k in range(max(2 * s["l"] for s in sh) + 1):
            need = [(a, b) for a, b in pairs if k in beam._compton_ks(sh[a]["l"], sh[b]["l"])]
            if not need:
                continue
            out = np.empty((q_A.size, len(need)))
            Mw = np.stack([P[a] * P[b] * w for a, b in need], axis=1)
            for i0 in range(0, q_A.size, 400):
                out[i0:i0 + 400] = spherical_jn(k, np.outer(q_b[i0:i0 + 400], r)) @ Mw
            for i, (a, b) in enumerate(need):
                R[(a, b, k)] = out[:, i]
        v = {"q_A": q_A, "R": R, "shells": [(s["n"], s["l"], s["occ"], s["eps"]) for s in sh]}
        beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_wh(atom, q_A):
        """
        Form factor and Waller-Hartree incoherent function of an atom (dict of _compton_atom, or Z for the
        LDA atom) at q (1/A), average-of-configuration occupations N_a of g_a = 2(2 l_a + 1) spin orbitals:
            f(q) = sum_a N_a R_0^aa(q)
            S(q) = Z - sum_a [N_a/g_a D_a + N_a(N_a - 1)/(g_a(g_a - 1)) (A_aa - D_a)]
                     - sum_{a != b} N_a N_b/(g_a g_b) A_ab
            A_ab = 2 (2l_a + 1)(2l_b + 1) sum_k (2k + 1) (l_a k l_b; 000)^2 R_k^ab(q)^2
            D_a  = 2 (2l_a + 1)^2 sum_k (2k + 1) (l_a k l_a; 000)^2 R_k^aa(q)^2 sum_m (l_a k l_a; -m 0 m)^2
        Returns f, S, S_shell (pair terms split evenly), f_shell, shells.
        """
        at = beam._compton_atom(atom) if not isinstance(atom, dict) else atom
        tab = beam._compton_radial_integrals(at)
        q_A = np.atleast_1d(np.asarray(q_A, dtype=np.float64))
        return beam._compton_wh_core(tab, q_A, q_A, np.ones_like(q_A), np.zeros_like(q_A))

    @staticmethod
    def _compton_wh_core(tab, q1, q2, cosg, G):
        """Shared sum of _compton_wh (q1 = q2, cos g = 1, G = 0) and _compton_wh_offdiag."""
        from scipy.special import eval_legendre
        sh = tab["shells"]
        ns = len(sh)
        same = np.array_equal(q1, q2) and np.all(cosg == 1.0)

        def R(key, q):
            return np.interp(q, tab["q_A"], tab["R"][key])
        Pk = {}

        def RR(key, k):
            if same:
                return R(key, q1) ** 2
            if k not in Pk:
                Pk[k] = eval_legendre(k, cosg)
            return R(key, q1) * R(key, q2) * Pk[k]
        X = np.zeros((ns, q1.size))
        first = np.zeros((ns, q1.size))
        f_sh = np.zeros((ns, q1.size))
        for a in range(ns):
            la, Na = sh[a][1], sh[a][2]
            ga = 2 * (2 * la + 1)
            f_sh[a] = Na * R((a, a, 0), q1)
            first[a] = Na * R((a, a, 0), G)
            Aaa = np.zeros(q1.size)
            Da = np.zeros(q1.size)
            for k in beam._compton_ks(la, la):
                c = (2 * k + 1) * beam._compton_w3j000_sq(la, k, la) * RR((a, a, k), k)
                Aaa += 2.0 * (2 * la + 1) ** 2 * c
                Da += 2.0 * (2 * la + 1) ** 2 * c * beam._compton_diag_msum(la, k)
            X[a] += Na / ga * Da + max(Na * (Na - 1.0), 0.0) / (ga * (ga - 1.0)) * (Aaa - Da)
            for b in range(a + 1, ns):
                lb, Nb = sh[b][1], sh[b][2]
                gb = 2 * (2 * lb + 1)
                Aab = np.zeros(q1.size)
                for k in beam._compton_ks(la, lb):
                    Aab += (2.0 * (2 * la + 1) * (2 * lb + 1) * (2 * k + 1) * beam._compton_w3j000_sq(la, k, lb)
                            * RR((a, b, k), k))
                t = Na * Nb / (ga * gb) * Aab
                X[a] += t
                X[b] += t
        S_sh = first - X
        return {"f": f_sh.sum(axis=0), "S": S_sh.sum(axis=0), "S_shell": S_sh, "f_shell": f_sh, "shells": sh}

    @staticmethod
    def _compton_wh_offdiag(atom, q1_A, q2_A, cosg, G_A):
        """
        Off-diagonal incoherent function S(q1, q2) of the standing-wave cross terms (|q1|, |q2|, cosine of
        their angle, |G| = |q1 - q2|), same occupations as _compton_wh:
            S(q1, q2) = sum_a N_a R_0^aa(G) - X(q1, q2),  X with R_k(q)^2 -> R_k(q1) R_k(q2) P_k(cos g).
        S(q, q) = S(q).  Returns (S_shell (ns, n), shells).
        """
        at = beam._compton_atom(atom) if not isinstance(atom, dict) else atom
        tab = beam._compton_radial_integrals(at)
        q1 = np.atleast_1d(np.asarray(q1_A, dtype=np.float64))
        sh = beam._compton_wh_core(tab, q1, np.broadcast_to(np.asarray(q2_A, np.float64), q1.shape).copy(),
                                   np.broadcast_to(np.asarray(cosg, np.float64), q1.shape).copy(),
                                   np.broadcast_to(np.asarray(G_A, np.float64), q1.shape).copy())
        return sh["S_shell"], sh["shells"]

    @staticmethod
    def _compton_orbital_profiles(atom, p_max=100.0, n_p=2001):
        """
        Shell Compton profiles per electron, J_a(p_z) = 1/2 int_|pz|^inf |chi_a(p)|^2 p dp,
        chi_a(p) = sqrt(2/pi) int P_a(r) r j_l(p r) dr (p in a.u.); the momentum integral runs on to
        16 p_max (geometric tail grid), so that J does not drop to 0 at p_max.  Returns (p, J (ns, n_p), shells).
        """
        from scipy.special import spherical_jn
        at = beam._compton_atom(atom) if not isinstance(atom, dict) else atom
        key = ("cpt_prof", at["key"], float(p_max), int(n_p))
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        r, h = at["r"], at["h"]
        p = np.linspace(0.0, float(p_max), int(n_p))
        pe = np.concatenate([p, np.geomspace(float(p_max) * (1.0 + 0.5 / int(n_p)), 16.0 * float(p_max), 800)])
        J = []
        for s in at["shells"]:
            w = s["P"] * r * r * h
            chi = np.empty(pe.size)
            for i0 in range(0, pe.size, 256):
                pb = pe[i0:i0 + 256]
                M = spherical_jn(s["l"], np.outer(pb, r))
                if pb[-1] > p_max:
                    # beyond p_max only the radii the grid resolves (dr = r h < pi / 4p): the outer part of a
                    # diffuse orbital adds nothing there but aliasing (a false plateau of J)
                    rc = np.pi / (4.0 * pb * h)
                    tap = np.clip(2.0 - 2.0 * r[None, :] / rc[:, None], 0.0, 1.0)
                    M = M * np.where(pb[:, None] > p_max, tap, 1.0)
                chi[i0:i0 + 256] = M @ w
            chi *= math.sqrt(2.0 / math.pi)
            d = chi * chi * pe
            cum = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(pe))])
            J.append(0.5 * (cum[-1] - cum)[:p.size])
        v = (p, np.array(J), [(s["n"], s["l"], s["occ"], s["eps"]) for s in at["shells"]])
        beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_heg_S_ideal(k):
        """Static structure factor of the ideal Fermi gas (Hartree-Fock), k = q / k_F."""
        k = np.asarray(k, dtype=np.float64)
        return np.where(k < 2.0, 0.75 * k - k ** 3 / 16.0, 1.0)

    @staticmethod
    def _compton_heg_params(rs):
        """
        Coefficients of S^c_ud(k) and S^c_uu(k) of Gori-Giorgi, Sacchetti & Bachelet (2000) at rs (bohr).
        c_1-c_3 from the exact small-k expansion, c_4-c_6 and alpha_4^ud, alpha_6^uu the fits (Eqs. 48-55);
        the remaining coefficients from the exact conditions instead of the printed closed forms (Eqs. 33,
        44, 45): on-top g_ud(0) = -(3 pi/4) q_F alpha_4^ud, g_uu(0) = 0, cusp g_uu''(0) = (pi/4) q_F alpha_6^uu.
        """
        rs = float(rs)
        qF = beam._CPT_GSB_ALPHA / rs
        wp = math.sqrt(3.0 / rs ** 3)
        Ah = 0.5 * beam._CPT_GSB_A
        Bd = beam._CPT_GSB_B - beam._CPT_GSB_BX2
        out = {"qF": qF, "wp": wp}
        for ch, Pp in (("ud", beam._CPT_GSB_UD), ("uu", beam._CPT_GSB_UU)):
            a = Pp["a"]
            b = (4.0 / (9.0 * math.pi)) ** (1.0 / 3.0) * math.pi * math.sqrt(3.0 / rs) + Pp["b1"]
            c = np.zeros(7)
            c[1] = -3.0 / 8.0
            c[2] = b * c[1] + qF ** 2 / (4.0 * wp)
            c[3] = b * b * c[1] / 2.0 + b * qF ** 2 / (4.0 * wp) + 1.0 / 32.0
            for i, n in enumerate((4, 5, 6)):
                c[n] = (Pp["lam"][i] + Pp["gam"][i] * rs) / (1.0 + rs ** 1.5)

            def E(j, c=c, b=b):
                return sum(c[n] * math.factorial(n + j) / b ** (n + j + 1) for n in range(1, 7))

            def Jm(m, p, a=a):
                return a ** (2 * m + 1 - 2 * p) * math.gamma(m + 0.5) * math.gamma(p - m - 0.5) / (2.0 * math.gamma(p))
            al = beam._CPT_GSB_ALPHA
            if ch == "ud":
                B_ = 0.5 * Bd
                k1 = 18.0 * math.pi * a * a * Ah / al
                k2t = math.exp(7.0 / (384.0 * math.pi * a ** 3 * Ah) - 81.0 / (128.0 * math.pi * al ** 3 * Ah)
                               - B_ / Ah - 0.5)
                a4 = -4.0 * (1.0 - k1 * rs * math.log(1.0 + k2t / rs)) / (3.0 * math.pi * qF * (1.0 + Pp["k3"] * rs * rs))
                g0 = -0.75 * math.pi * qF * a4
                a6 = ((g0 - 1.0) / 3.0 - E(2) - a4 * Jm(6, 7)) / Jm(5, 7)
                out[ch] = {"a": a, "b": b, "c": c, "alpha4": a4, "alpha6": a6, "g0": g0}
            else:
                B_ = beam._CPT_GSB_BX2 + 0.5 * Bd
                p1 = 33.0 * math.pi * Ah * a ** 4 / al
                p2 = math.exp(7.0 / (960.0 * math.pi * a ** 5 * Ah) - 81.0 / (128.0 * math.pi * al ** 3 * Ah)
                              - B_ / Ah - 0.5)
                a6 = 8.0 * (1.0 - p1 * rs * math.log(1.0 + p2 / rs)) / (5.0 * math.pi * qF * (1.0 + Pp["p3"] * rs * rs))
                M = np.array([[Jm(5, 9), Jm(6, 9)], [Jm(6, 9), Jm(7, 9)]])
                rhs = np.array([-E(2) - a6 * Jm(7, 9), 0.4 - 0.25 * math.pi * qF * a6 - E(4) - a6 * Jm(8, 9)])
                a10, a8 = np.linalg.solve(M, rhs)
                out[ch] = {"a": a, "b": b, "c": c, "alpha6": a6, "alpha8": float(a8), "alpha10": float(a10)}
        return out

    @staticmethod
    def _compton_heg_S(k, rs, model="gsb"):
        """Static structure factor of the unpolarized electron gas, k = q / k_F; model "gsb" (QMC fit, rs 0.8-10) or "ideal"."""
        k = np.asarray(k, dtype=np.float64)
        if model != "gsb":
            return beam._compton_heg_S_ideal(k)
        p = beam._compton_heg_params(rs)
        ud, uu = p["ud"], p["uu"]
        Sud = (np.exp(-ud["b"] * k) * sum(ud["c"][n] * k ** n for n in range(1, 7))
               + (ud["alpha6"] * k ** 8 + ud["alpha4"] * k ** 10) / (ud["a"] ** 2 + k * k) ** 7)
        Suu = (np.exp(-uu["b"] * k) * sum(uu["c"][n] * k ** n for n in range(1, 7))
               + (uu["alpha10"] * k ** 8 + uu["alpha8"] * k ** 10 + uu["alpha6"] * k ** 12) / (uu["a"] ** 2 + k * k) ** 9)
        return beam._compton_heg_S_ideal(k) + Sud + Suu

    @staticmethod
    def _compton_z(symbol):
        import xraylib
        return int(xraylib.SymbolToAtomicNumber(str(symbol)))

    @staticmethod
    def _compton_valence_shells(symbol):
        """Conduction shells of a metal (configuration order): the outermost-n s and p shells unless they close s2 p6."""
        if str(symbol) not in beam._CPT_METALS:
            return []
        sh = beam._compton_configuration(beam._compton_z(symbol))
        nmax = max(n for n, _, _ in sh)
        idx = [i for i, (n, l, _) in enumerate(sh) if n == nmax and l <= 1]
        occ = {sh[i][1]: sh[i][2] for i in idx}
        return [] if occ.get(0, 0) == 2 and occ.get(1, 0) == 6 else idx

    @staticmethod
    def _compton_species_tables(symbol, q_max_perA=60.0, dq_perA=0.02):
        """
        Incoherent tables of one species on q (1/A): S_hub (Hubbell S(x, Z), x = q / 4 pi, xraylib, ~q^2 below
        x = 1e-3), S_lda and S_shell_lda of the LDA atom, S_shell = S_hub split in the LDA proportions,
        valence (conduction shells), n_val.  Cached.
        """
        import xraylib
        key = ("cpt_species", str(symbol), float(q_max_perA), float(dq_perA))
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        Z = beam._compton_z(symbol)
        q = np.arange(0.0, q_max_perA + 0.5 * dq_perA, dq_perA)
        xs = q / (4.0 * np.pi)
        S_hub = np.array([xraylib.SF_Compt(Z, float(max(x_, 1e-3))) for x_ in xs])
        lo = xs < 1e-3
        i1 = int(np.argmax(~lo))
        S_hub[lo] = S_hub[i1] * (xs[lo] / xs[i1]) ** 2
        wh = beam._compton_wh(Z, q)
        frac = wh["S_shell"] / np.maximum(wh["S"], 1e-300)[None, :]
        frac[:, 0] = frac[:, 1]
        vi = beam._compton_valence_shells(symbol)
        v = {"symbol": str(symbol), "Z": Z, "q_A": q, "S_hub": S_hub, "S_lda": wh["S"],
             "S_shell_lda": wh["S_shell"], "S_shell": frac * S_hub[None, :], "f_lda": wh["f"],
             "shells": wh["shells"], "valence": vi, "n_val": float(sum(wh["shells"][i][2] for i in vi))}
        beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_kF(n_val_perA3):
        """Fermi wave number (1/A) and rs (bohr) of an electron gas of n electrons / A^3."""
        n_b = np.asarray(n_val_perA3, dtype=np.float64) * beam._CPT_BOHR_A ** 3
        return ((3.0 * np.pi ** 2 * n_b) ** (1.0 / 3.0) / beam._CPT_BOHR_A,
                (3.0 / (4.0 * np.pi * np.maximum(n_b, 1e-300))) ** (1.0 / 3.0))

    @staticmethod
    def _compton_species_S(symbol, q_A, n_val_perA3=None, model="gsb", parts=False):
        """
        Incoherent function of one atom at q (1/A): Hubbell S of the free atom (n_val_perA3 None), or the
        bound shells plus n_val S_gas(q / k_F) of the conduction electrons at that density (1/A^3; rs
        clipped to 0.8-10).  parts: (S, S_bound, S_gas).
        """
        T = beam._compton_species_tables(symbol)
        q = np.asarray(q_A, dtype=np.float64)
        S_sh = np.array([np.interp(q, T["q_A"], s) for s in T["S_shell"]])
        vi = T["valence"]
        if n_val_perA3 is None or not vi:
            S = S_sh.sum(axis=0)
            return (S, S, np.zeros_like(S)) if parts else S
        bound = np.delete(S_sh, vi, axis=0).sum(axis=0)
        rs = float(np.clip(beam._compton_kF(n_val_perA3)[1], 0.8, 10.0))
        kF = beam._CPT_GSB_ALPHA / rs / beam._CPT_BOHR_A
        gas = T["n_val"] * beam._compton_heg_S(q / kF, rs, model=model)
        return (bound + gas, bound, gas) if parts else bound + gas

    @staticmethod
    def _compton_species_offdiag(symbol, q1_A, q2_A, cosg, G_A, include_valence=None):
        """
        Off-diagonal incoherent function of one atom: LDA shells scaled to Hubbell at q = sqrt(q1 q2); the
        conduction shells of a metal add none (uniform gas) unless include_valence.
        """
        T = beam._compton_species_tables(symbol)
        q1 = np.atleast_1d(np.asarray(q1_A, dtype=np.float64))
        q2 = np.broadcast_to(np.asarray(q2_A, dtype=np.float64), q1.shape)
        Ssh, _ = beam._compton_wh_offdiag(T["Z"], q1, q2, cosg, G_A)
        qm = np.sqrt(q1 * q2)
        scale = np.interp(qm, T["q_A"], T["S_hub"]) / np.maximum(np.interp(qm, T["q_A"], T["S_lda"]), 1e-300)
        keep = np.ones(Ssh.shape[0], bool)
        if T["valence"] and not include_valence:
            keep[T["valence"]] = False
        return Ssh[keep].sum(axis=0) * scale

    # -------------------------------------------------------------------------
    # Relativistic and condensed-matter atoms of the Compton layer.  Dirac-Kohn-Sham radial equations
    # (point nucleus, LDA with the MacDonald-Vosko relativistic exchange factor) for the free atom and for
    # the atom in its Wigner-Seitz sphere (atomic-sphere approximation: bound subshells at the band-centre
    # condition R P'/P = -l, conduction electrons uniform in the sphere).  Waller-Hartree sums in j-subshells.
    # -------------------------------------------------------------------------
    _CPT_C = 137.0359895                # speed of light (a.u.), as the NIST atomic reference data
    _CPT_K_HA = 1.0 / 315775.02480407   # Hartree per kelvin
    _CPT_TABLE_VERSION = 4
    # photoemission d bands of the noble metals, eV below E_F (top, bottom)
    _CPT_D_BAND = {"Cu": (2.0, 5.3), "Ag": (4.0, 7.5), "Au": (2.0, 7.8)}

    @staticmethod
    def _compton_mv(n, c=None):
        """MacDonald-Vosko relativistic exchange: (Phi, Psi), eps_x = eps_x^NR Phi, v_x = v_x^NR Psi."""
        n = np.asarray(n, dtype=np.float64)
        beta = (3.0 * np.pi ** 2 * np.maximum(n, 1e-300)) ** (1.0 / 3.0) / (beam._CPT_C if c is None else float(c))
        eta = np.sqrt(1.0 + beta * beta)
        ash = np.arcsinh(beta)
        small = beta < 1e-4
        bb = np.where(small, 1.0, beta)
        u = np.where(small, 2.0 * beta / 3.0, eta / bb - ash / bb ** 2)
        return 1.0 - 1.5 * u * u, np.where(small, 1.0 - beta * beta, -0.5 + 1.5 * ash / (bb * eta))

    @staticmethod
    def _compton_dirac_rk4():
        """RK4 on x = ln r: dP/dx = -k P + r (2c + (e - V)/c) Q, dQ/dx = -r (e - V)/c P + k Q (numba once)."""
        f = beam._DB_CACHE.get("cpt_dirac_rk4")
        if f is not None:
            return f

        def rk4(V, Vm, r, rm, h, kappa, eps, c, P0, Q0, i0, i1, step):
            P = np.zeros(V.size)
            Q = np.zeros(V.size)
            P[i0] = P0
            Q[i0] = Q0
            hh = h * step
            i = i0
            while (i - i1) * step < 0:
                j = i + step
                im = i if step > 0 else i - 1
                p, q = P[i], Q[i]
                a1 = r[i] * (2.0 * c + (eps - V[i]) / c)
                b1 = r[i] * (eps - V[i]) / c
                k1p = hh * (-kappa * p + a1 * q)
                k1q = hh * (-b1 * p + kappa * q)
                am = rm[im] * (2.0 * c + (eps - Vm[im]) / c)
                bm = rm[im] * (eps - Vm[im]) / c
                k2p = hh * (-kappa * (p + 0.5 * k1p) + am * (q + 0.5 * k1q))
                k2q = hh * (-bm * (p + 0.5 * k1p) + kappa * (q + 0.5 * k1q))
                k3p = hh * (-kappa * (p + 0.5 * k2p) + am * (q + 0.5 * k2q))
                k3q = hh * (-bm * (p + 0.5 * k2p) + kappa * (q + 0.5 * k2q))
                a4 = r[j] * (2.0 * c + (eps - V[j]) / c)
                b4 = r[j] * (eps - V[j]) / c
                k4p = hh * (-kappa * (p + k3p) + a4 * (q + k3q))
                k4q = hh * (-b4 * (p + k3p) + kappa * (q + k3q))
                P[j] = p + (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0
                Q[j] = q + (k1q + 2.0 * k2q + 2.0 * k3q + k4q) / 6.0
                i = j
            return P, Q
        try:
            import numba
            f = numba.njit(cache=False)(rk4)
        except Exception:
            f = rk4
        beam._DB_CACHE["cpt_dirac_rk4"] = f
        return f

    @staticmethod
    def _compton_midpoints(V):
        """V at x + h/2 (4-point Lagrange, 3-point at the ends)."""
        Vm = np.empty(V.size - 1)
        Vm[1:-1] = (-V[:-3] + 9.0 * V[1:-2] + 9.0 * V[2:-1] - V[3:]) / 16.0
        Vm[0] = (3.0 * V[0] + 6.0 * V[1] - V[2]) / 8.0
        Vm[-1] = (3.0 * V[-1] + 6.0 * V[-2] - V[-3]) / 8.0
        return Vm

    @staticmethod
    def _compton_dirac_shoot(V, Vm, r, rm, h, kappa, eps, Zn, c, D=None):
        """
        Dirac solution at eps: outward to the outer turning point m, inward from the practical infinity
        (decaying) or, D not None and the practical infinity beyond the last point R, from R with
        R P'(R)/P(R) = D (D <= -1e5: P(R) = 0); matched in P at m.  (P, Q with int (P^2 + Q^2) dr = 1 on
        the grid, nodes of P, energy correction c P (Q_out - Q_in) / norm.)
        """
        l = kappa if kappa > 0 else -kappa - 1
        N = r.size
        g = eps - V - l * (l + 1) / (2.0 * r * r)
        pos = np.nonzero(g > 0.0)[0]
        if pos.size == 0:
            return None, None, -1, None
        m = int(min(max(pos[-1], 8), N - 5))
        kap = np.sqrt(np.maximum(-(eps - V[m:]) * (2.0 + (eps - V[m:]) / c ** 2), 0.0))
        ii = np.nonzero(np.cumsum(kap * r[m:]) * h > 75.0)[0]
        rk4 = beam._compton_dirac_rk4()
        gam = math.sqrt(kappa * kappa - (Zn / c) ** 2)
        P0 = r[0] ** gam
        Po, Qo = rk4(V, Vm, r, rm, h, float(kappa), eps, c, P0, P0 * (gam + kappa) * c / Zn, 0, m, 1)
        if ii.size and m + int(ii[0]) < N - 1:
            i0 = max(m + int(ii[0]), m + 4)
            lam = math.sqrt(max(-(eps - V[i0]) * (2.0 + (eps - V[i0]) / c ** 2), 1e-30))
            Pi0, Qi0 = 1e-30, -lam / (2.0 * c + (eps - V[i0]) / c) * 1e-30
        elif D is None:
            i0 = N - 1
            lam = math.sqrt(max(-(eps - V[i0]) * (2.0 + (eps - V[i0]) / c ** 2), 1e-30))
            Pi0, Qi0 = 1e-30, -lam / (2.0 * c + (eps - V[i0]) / c) * 1e-30
        elif D <= -1e5:
            i0, Pi0, Qi0 = N - 1, 0.0, 1.0
        else:
            i0 = N - 1
            Pi0, Qi0 = 1.0, (D + kappa) / r[i0] / (2.0 * c + (eps - V[i0]) / c)
        Pi, Qi = rk4(V, Vm, r, rm, h, float(kappa), eps, c, Pi0, Qi0, i0, m, -1)
        if Pi[m] == 0.0 or not np.isfinite(Pi[m]) or not np.isfinite(Po[m]):
            return None, None, -1, None
        s = Po[m] / Pi[m]
        P = np.zeros(N)
        Q = np.zeros(N)
        P[:m + 1], Q[:m + 1] = Po[:m + 1], Qo[:m + 1]
        P[m + 1:i0 + 1], Q[m + 1:i0 + 1] = s * Pi[m + 1:i0 + 1], s * Qi[m + 1:i0 + 1]
        sg = np.sign(P[1:i0 + 1])
        sg = sg[sg != 0]
        nodes = int(np.count_nonzero(sg[1:] != sg[:-1]))
        f = (P * P + Q * Q) * r
        norm = float((np.sum(f) - 0.5 * (f[0] + f[-1])) * h)     # trapezoid (orbitals cut at R stay normalized)
        if not np.isfinite(norm) or norm <= 0:
            return None, None, nodes, None
        sq = math.sqrt(norm)
        return P / sq, Q / sq, nodes, c * P[m] * (Qo[m] - s * Qi[m]) / norm

    @staticmethod
    def _compton_dirac_solve(V, Vm, r, rm, h, n, kappa, Zn, c, D=None, eps_guess=None, tol=1e-12, max_iter=300):
        """Bound state (n, kappa): (eps, P, Q), bisection on the node count + energy corrections."""
        l = kappa if kappa > 0 else -kappa - 1
        n_nodes = n - l - 1
        lo = max(float(np.min(V)) - 1.0, -c * c)
        hi = 0.0 if D is None else float(np.max(V)) + 50.0
        e = float(eps_guess) if eps_guess is not None and lo < eps_guess < hi else 0.5 * (lo + hi)
        P = Q = None
        for _ in range(max_iter):
            P, Q, nodes, de = beam._compton_dirac_shoot(V, Vm, r, rm, h, kappa, e, Zn, c, D)
            if P is None or nodes < n_nodes:
                lo = e
                e = 0.5 * (lo + hi)
                continue
            if nodes > n_nodes:
                hi = e
                e = 0.5 * (lo + hi)
                continue
            if de > 0:
                lo = max(lo, e)
            else:
                hi = min(hi, e)
            e_new = e + de
            if not (lo < e_new < hi):
                e_new = 0.5 * (lo + hi)
            if abs(e_new - e) < tol * max(1.0, abs(e)):
                e = e_new
                P, Q, nodes, de = beam._compton_dirac_shoot(V, Vm, r, rm, h, kappa, e, Zn, c, D)
                break
            e = e_new
        return e, P, Q

    @staticmethod
    def _compton_kappa_orbitals(shells):
        """(n, l, kappa, occupation) with each (n, l) occupation split over j = l -+ 1/2 by 2j + 1."""
        out = []
        for n_, l_, o in shells:
            if l_ == 0:
                out.append((n_, 0, -1, float(o)))
            else:
                out.append((n_, l_, l_, o * l_ / (2 * l_ + 1.0)))
                out.append((n_, l_, -(l_ + 1), o * (l_ + 1.0) / (2 * l_ + 1.0)))
        return out

    @staticmethod
    def _compton_dirac_atom(Z, R=None, conduction=(), xc="pw92", coulomb=False, shells=None, c=None,
                            n_grid=None, r_min=1e-6, r_max=60.0, tol=1e-8, max_scf=400, mix=0.3, D=None):
        """
        Dirac-Kohn-Sham atom (spherical, average-of-configuration occupations split over j by 2j + 1).
        R None: free atom on [r_min, r_max].  R (bohr): Wigner-Seitz sphere; bound subshells with
        R P'/P = D (None: -l, band centre) and normalized in the sphere, the conduction shells (n, l) as a
        uniform density.  coulomb: orbitals of -Z/r (shells required).  Returns dict key, Z, R, r, h,
        orbs [(n, l, kappa, occ, eps, P, Q)] (bound subshells), n (bohr^-3), Zc, E_total (free atoms),
        iterations, converged.  Cached.
        """
        Z = int(Z)
        c = beam._CPT_C if c is None else float(c)
        sh_in = tuple((int(a), int(b), float(o)) for a, b, o in shells) if shells is not None else None
        cond = tuple(sorted((int(a), int(b)) for a, b in conduction))
        key = ("cpt_datom", Z, None if R is None else round(float(R), 8), cond, str(xc), bool(coulomb), sh_in, c,
               n_grid, float(r_min), float(r_max), D)
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        shl = list(sh_in) if sh_in is not None else beam._compton_configuration(Z)
        allk = beam._compton_kappa_orbitals(shl)
        spec = [t for t in allk if (t[0], t[1]) not in set(cond)]
        Zc = float(Z - sum(t[3] for t in spec))
        ng = int(n_grid or (8000 if R is None else 6000))
        x = np.linspace(math.log(r_min), math.log(r_max if R is None else float(R)), ng)
        h = float(x[1] - x[0])
        r = np.exp(x)
        rm = np.exp(x[:-1] + 0.5 * h)
        w = 4.0 * np.pi * r ** 3 * h
        if coulomb:
            V = -Z / r
            Vm = -Z / rm
            orbs = []
            for n_, l_, k_, o in spec:
                e, P, Q = beam._compton_dirac_solve(V, Vm, r, rm, h, n_, k_, float(Z), c, D)
                orbs.append((n_, l_, k_, o, e, P, Q))
            nd = sum(o * (P * P + Q * Q) for _, _, _, o, _, P, Q in orbs) / (4.0 * np.pi * r * r)
            out = {"key": key, "Z": Z, "R": R, "r": r, "h": h, "orbs": orbs, "n": nd, "Zc": Zc,
                   "E_total": float(sum(o * e for _, _, _, o, e, _, _ in orbs)), "iterations": 0, "converged": True}
            beam._DB_CACHE[key] = out
            return out
        if R is None:
            zeff = beam._compton_slater_zeff(shl)
            nd = np.zeros_like(r)
            for n_, l_, o in shl:
                zeta = zeff[(n_, l_)] / n_
                lnP2 = (2 * n_) * np.log(r) - 2.0 * zeta * r + (2 * n_ + 1) * math.log(2.0 * zeta) - math.lgamma(2 * n_ + 1)
                nd += o * np.exp(lnP2) / (4.0 * np.pi * r * r)
            nc = 0.0
        else:
            fa = beam._compton_dirac_atom(Z, xc=xc, c=c)
            nb = np.zeros_like(r)
            for o in fa["orbs"]:
                if (o[0], o[1]) not in set(cond):
                    nb += o[3] * np.interp(r, fa["r"], o[5] ** 2 + o[6] ** 2) / (4.0 * np.pi * r * r)
            nb *= sum(t[3] for t in spec) / max(float(np.sum(nb * w)), 1e-300)
            nc = Zc / (4.0 * np.pi * float(R) ** 3 / 3.0)
            nd = nb + nc

        def potential(nd_):
            qin = 4.0 * np.pi * np.concatenate([[0.0], np.cumsum(0.5 * (nd_[1:] * r[1:] ** 3 + nd_[:-1] * r[:-1] ** 3) * h)])
            t = nd_ * r * r
            qout = 4.0 * np.pi * np.concatenate([np.cumsum((0.5 * (t[1:] + t[:-1]) * h)[::-1])[::-1], [0.0]])
            VH = qin / r + qout
            return -Z / r + VH + beam._compton_lda_xc(nd_, xc, rel=True, c=c)[1], VH
        V, _ = potential(nd)
        eps = {}
        conv = False
        it = 0
        orbs = []
        for it in range(1, int(max_scf) + 1):
            Vm = beam._compton_midpoints(V)
            nd_new = np.full_like(r, nc)
            orbs = []
            for n_, l_, k_, o in spec:
                e, P, Q = beam._compton_dirac_solve(V, Vm, r, rm, h, n_, k_, float(Z), c,
                                                    None if R is None else (-float(l_) if D is None else D),
                                                    eps.get((n_, k_)))
                eps[(n_, k_)] = e
                orbs.append((n_, l_, k_, o, e, P, Q))
                nd_new += o * (P * P + Q * Q) / (4.0 * np.pi * r * r)
            V_new, _ = potential(nd_new)
            nd = nd_new
            if np.max(np.abs((V_new - V) * r)) < tol:
                V = V_new
                conv = True
                break
            V = V + mix * (V_new - V)
        E = None
        if R is None:
            epsxc, vxc = beam._compton_lda_xc(nd, xc, rel=True, c=c)
            _, VH = potential(nd)
            E = float(sum(o * e for _, _, _, o, e, _, _ in orbs) - 0.5 * np.sum(VH * nd * w)
                      + np.sum((epsxc - vxc) * nd * w))
        out = {"key": key, "Z": Z, "R": R, "r": r, "h": h, "orbs": orbs, "n": nd, "Zc": Zc, "E_total": E,
               "iterations": it, "converged": conv}
        beam._DB_CACHE[key] = out
        return out

    @staticmethod
    def _compton_w3j_half_sq(ja2, k, jb2):
        """(j_a k j_b; 1/2 0 -1/2)^2, j = j2 / 2."""
        key = ("cpt_w3jh", ja2, k, jb2)
        v = beam._DB_CACHE.get(key)
        if v is None:
            from sympy import Rational
            from sympy.physics.wigner import wigner_3j
            v = float(wigner_3j(Rational(ja2, 2), k, Rational(jb2, 2), Rational(1, 2), 0, Rational(-1, 2))) ** 2
            beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_diag_msum_j(j2, k):
        """sum_m (j k j; -m 0 m)^2, j = j2 / 2."""
        key = ("cpt_w3jmh", j2, k)
        v = beam._DB_CACHE.get(key)
        if v is None:
            from sympy import Rational
            from sympy.physics.wigner import wigner_3j
            v = float(sum(float(wigner_3j(Rational(j2, 2), k, Rational(j2, 2), Rational(-m2, 2), 0,
                                          Rational(m2, 2))) ** 2 for m2 in range(-j2, j2 + 1, 2)))
            beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_wh_poly(atom, q_A, sub=2):
        """
        Occupation polynomials of the Waller-Hartree function of Dirac orbitals (j-subshells i of the (n, l)
        shells s, g_i = 2 j_i + 1, N_i = N_s g_i / 2(2 l_s + 1)), on q (1/A):
            S_s(q; N) = L_s(q) N_s - sum_t Q_st(q) N_s N_t,
        A_ij = (2j_i+1)(2j_j+1) sum_k (2k+1) (j_i k j_j; 1/2 0 -1/2)^2 R_k^ij(q)^2, D_i = A_ii-terms times
        sum_m (j k j; -m 0 m)^2, R_k^ij = int (P_i P_j + Q_i Q_j) j_k(q r) dr (l_i + k + l_j even).
        Returns q_A, shells [(n, l)], L (ns, nq), Q (ns, ns, nq), f0 (ns, nq) (form factor per electron).
        """
        from scipy.special import spherical_jn
        q_A = np.asarray(q_A, dtype=np.float64)
        qb = q_A * beam._CPT_BOHR_A
        orbs = atom["orbs"]
        if atom.get("R") is not None:
            sub = 1                  # orbitals cut at R: the grid's own trapezoid rule, as their normalization
        r = atom["r"][::sub]
        w = r * atom["h"] * sub
        if atom.get("R") is not None:
            w[0] *= 0.5
            w[-1] *= 0.5
        nl = []
        for o in orbs:
            if (o[0], o[1]) not in nl:
                nl.append((o[0], o[1]))
        si = [nl.index((o[0], o[1])) for o in orbs]
        j2 = [2 * o[1] + 1 if o[2] < 0 else 2 * o[1] - 1 for o in orbs]
        ns, no = len(nl), len(orbs)
        need = {}
        for a in range(no):
            for b in range(a, no):
                for k in range(abs(j2[a] - j2[b]) // 2, (j2[a] + j2[b]) // 2 + 1):
                    if (orbs[a][1] + k + orbs[b][1]) % 2 == 0:
                        need.setdefault(k, []).append((a, b))
        Rk = {}
        for k, prs in need.items():
            M = np.stack([(orbs[a][5][::sub] * orbs[b][5][::sub] + orbs[a][6][::sub] * orbs[b][6][::sub]) * w
                          for a, b in prs], axis=1)
            res = np.empty((qb.size, len(prs)))
            for i0 in range(0, qb.size, 400):
                res[i0:i0 + 400] = spherical_jn(k, np.outer(qb[i0:i0 + 400], r)) @ M
            for i, (a, b) in enumerate(prs):
                Rk[(a, b, k)] = res[:, i]
        G = [2 * (2 * l + 1) for _, l in nl]
        L = np.zeros((ns, qb.size))
        Qm = np.zeros((ns, ns, qb.size))
        f0 = np.zeros((ns, qb.size))
        for a in range(no):
            s, ga = si[a], j2[a] + 1
            L[s] += ga / G[s]
            f0[s] += ga / G[s] * Rk[(a, a, 0)]
            A = np.zeros(qb.size)
            Dd = np.zeros(qb.size)
            for k in range(0, j2[a] + 1):
                if (a, a, k) not in Rk:
                    continue
                cterm = (2 * k + 1) * ga * ga * beam._compton_w3j_half_sq(j2[a], k, j2[a]) * Rk[(a, a, k)] ** 2
                A += cterm
                Dd += cterm * beam._compton_diag_msum_j(j2[a], k)
            L[s] -= (Dd - (A - Dd) / (ga - 1.0)) / G[s]
            Qm[s, s] += ga * (A - Dd) / (G[s] ** 2 * (ga - 1.0))
            for b in range(a + 1, no):
                t, gb = si[b], j2[b] + 1
                Aab = np.zeros(qb.size)
                for k in range(abs(j2[a] - j2[b]) // 2, (j2[a] + j2[b]) // 2 + 1):
                    if (a, b, k) in Rk:
                        Aab += (2 * k + 1) * ga * gb * beam._compton_w3j_half_sq(j2[a], k, j2[b]) * Rk[(a, b, k)] ** 2
                # ordered spin-orbital pairs: (i, j) and (j, i), one to each subshell's shell
                if s == t:
                    Qm[s, s] += 2.0 * Aab / G[s] ** 2
                else:
                    Qm[s, t] += Aab / (G[s] * G[t])
                    Qm[t, s] += Aab / (G[s] * G[t])
        return {"q_A": q_A, "shells": nl, "L": L, "Q": Qm, "f0": f0}

    @staticmethod
    def _compton_poly_S(poly, occ):
        """Per-shell S_s(q; N) of _compton_wh_poly for shell occupations N (dict (n, l) -> N or a sequence)."""
        nl = poly["shells"]
        N = np.array([float(occ.get(s, 0.0)) for s in nl] if isinstance(occ, dict) else occ, dtype=np.float64)
        return N[:, None] * poly["L"] - N[:, None] * np.einsum("stq,t->sq", poly["Q"], N)
    # -------------------------------------------------------------------------
    # Electron gas at finite temperature (a.u.).  Static structure factor
    #   S(q) = -(T/n) sum_l chi(q, i nu_l),  chi = chi0 / (1 - v_q (1 - G(q)) chi0),  v_q = 4 pi / q^2,
    # chi0 the finite-T Lindhard function at imaginary frequency, G the static local field of the T = 0 gas that
    # reproduces the QMC S(q) (Gori-Giorgi et al. 2000), held at G(q_c) (q/q_c)^2 below q_c = 0.5 k_F (the
    # compressibility form) and fixed in T.  S(q; rs, T) = S_QMC(q; rs) + S_G(q; T) - S_G(q; 0).
    # -------------------------------------------------------------------------
    @staticmethod
    def _compton_gl(n):
        key = ("cpt_gl", int(n))
        v = beam._DB_CACHE.get(key)
        if v is None:
            v = np.polynomial.legendre.leggauss(int(n))
            beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_fd_half(eta, n_nodes=400):
        """Fermi-Dirac integral int_0^inf t^1/2 / (1 + e^(t - eta)) dt (eta > 20: split at t = eta)."""
        eta = np.atleast_1d(np.asarray(eta, dtype=np.float64))
        x, w = beam._compton_gl(n_nodes)
        out = np.empty_like(eta)
        for i, e in enumerate(eta):
            if e > 20.0:
                u = 30.0 * (x + 1.0)
                wu = 30.0 * w / (1.0 + np.exp(u))
                out[i] = (2.0 / 3.0 * e ** 1.5 - np.sum(np.where(u < e, wu * np.sqrt(np.maximum(e - u, 0.0)), 0.0))
                          + np.sum(wu * np.sqrt(e + u)))
            else:
                smax = math.sqrt(max(e, 0.0) + 60.0)
                s = 0.5 * smax * (x + 1.0)
                out[i] = float(np.sum(0.5 * smax * w * 2.0 * s * s * np.exp(-np.logaddexp(0.0, s * s - e))))
        return out

    @staticmethod
    def _compton_fd_n(mu, T):
        """Density (bohr^-3, both spins) of the ideal Fermi gas at chemical potential mu and T (Ha)."""
        if T <= 0:
            return (2.0 * max(mu, 0.0)) ** 1.5 / (3.0 * math.pi ** 2)
        return math.sqrt(2.0) / math.pi ** 2 * T ** 1.5 * float(beam._compton_fd_half(mu / T)[0])

    @staticmethod
    def _compton_fd_mu(n, T):
        """Chemical potential (Ha) of the ideal Fermi gas of density n (bohr^-3) at T (Ha)."""
        from scipy.optimize import brentq
        EF = 0.5 * (3.0 * math.pi ** 2 * n) ** (2.0 / 3.0)
        if T <= 0:
            return EF
        lo = min(T * math.log(max(n * (2.0 * math.pi / T) ** 1.5 / 2.0, 1e-300)), EF) - 5.0 * T - 1.0
        return brentq(lambda m: beam._compton_fd_n(m, T) - n, lo, EF + 5.0 * T + 1.0,
                      xtol=1e-14 * max(EF, T), rtol=1e-14, maxiter=500)

    @staticmethod
    def _compton_lindhard_G(k, q, nu):
        """int_0^k k' ln[((q^2 + 2k'q)^2 + 4nu^2) / ((q^2 - 2k'q)^2 + 4nu^2)] dk' (closed form; 1/nu^2 series
        to third order where 4nu^2 > 1e3 (q^2 + 2kq)^2)."""
        k, q, nu = np.broadcast_arrays(np.asarray(k, np.float64), np.asarray(q, np.float64),
                                       np.asarray(nu, np.float64))
        c = 2.0 * nu
        c2 = c * c
        q2 = q * q
        wp = q2 + 2.0 * q * k
        wm = q2 - 2.0 * q * k
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            def Aw(w_):
                s_ = w_ * w_ + c2
                return np.where(s_ > 1e-300, 0.5 * s_ * np.log(s_) - 0.5 * w_ * w_, 0.0)

            def Bw(w_):
                s_ = w_ * w_ + c2
                at = np.where(c > 0, 2.0 * c * np.arctan(w_ / np.where(c > 0, c, 1.0)), 0.0)
                return np.where(s_ > 1e-300, w_ * np.log(s_) - 2.0 * w_ + at, 0.0)
            closed = ((Aw(wp) - q2 * Bw(wp)) - (Aw(wm) - q2 * Bw(wm))) / (4.0 * q2)
            ic2 = 1.0 / np.where(c2 > 0, c2, 1.0)
            k3, k5, k7 = k ** 3, k ** 5, k ** 7
            series = (8.0 * q2 * q * k3 / 3.0 * ic2
                      - 8.0 * q2 * q * (q2 * q2 * k3 / 3.0 + 4.0 * q2 * k5 / 5.0) * ic2 * ic2
                      + (8.0 * q2 ** 5 * q * k3 + 64.0 * q2 ** 3 * q ** 3 * k5 + 384.0 / 7.0 * q2 * q ** 5 * k7)
                      / 3.0 * ic2 ** 3)
        return np.where(c2 > 1e3 * wp * wp, series, closed)

    @staticmethod
    def _compton_chi0(q, nu, T, mu, n_nodes=256):
        """Lindhard function (both spins) at imaginary frequency nu: -(1/2 pi^2 q) int (-df/dk) G(k) dk; T = 0
        closed form at k_F = sqrt(2 mu)."""
        q = np.asarray(q, np.float64)
        nu = np.asarray(nu, np.float64)
        if T <= 0:
            return -beam._compton_lindhard_G(math.sqrt(2.0 * mu), q, nu) / (2.0 * math.pi ** 2 * q)
        ylo = max(-mu / T, -40.0)
        yhi = max(40.0, ylo + 60.0)
        x, w = beam._compton_gl(n_nodes)
        segs = [(ylo, yhi)]
        if np.ndim(q) == 0:
            yk = (0.125 * float(q) ** 2 - mu) / T          # k = q/2: log kink of the static term
            if ylo < yk < yhi:
                segs = [(ylo, yk), (yk, yhi)]
        y = np.concatenate([0.5 * (b - a) * (x + 1.0) + a for a, b in segs])
        e = np.exp(-np.abs(y))
        wy = np.concatenate([0.5 * (b - a) * w for a, b in segs]) * e / (1.0 + e) ** 2
        k = np.sqrt(np.maximum(2.0 * (mu + y * T), 0.0))
        shp = np.broadcast(q, nu).shape
        G = beam._compton_lindhard_G(k, np.broadcast_to(q, shp)[..., None], np.broadcast_to(nu, shp)[..., None])
        return -np.sum(G * wy, axis=-1) / (2.0 * math.pi ** 2 * np.broadcast_to(q, shp))

    @staticmethod
    def _compton_heg_S_G0(q, n, G, n_nu=200):
        """T = 0 static structure factor with static local field G (array like q): imaginary-frequency integral.
        Returns S and (nu, dnu, chi0) for reuse."""
        q = np.atleast_1d(np.asarray(q, np.float64))
        kF = (3.0 * math.pi ** 2 * n) ** (1.0 / 3.0)
        t, w = beam._compton_gl(n_nu)
        t = 0.5 * (t + 1.0)
        nu0 = (0.5 * q * q + q * kF)[:, None] + math.sqrt(4.0 * math.pi * n)
        nu = nu0 * t[None, :] / (1.0 - t[None, :])
        dnu = nu0 * 0.5 * w[None, :] / (1.0 - t[None, :]) ** 2
        chi0 = beam._compton_chi0(q[:, None], nu, 0.0, 0.5 * kF * kF)
        v = 4.0 * math.pi / q ** 2
        Gq = np.broadcast_to(np.asarray(G, np.float64), q.shape)[:, None]
        chi = chi0 / (1.0 - v[:, None] * (1.0 - Gq) * chi0)
        return -np.sum(chi * dnu, axis=1) / (n * math.pi), (nu, dnu, chi0)

    @staticmethod
    def _compton_heg_S_GT(q, n, T, G, mu=None, n_nodes=256, n_tail=96, l_factor=5.0, l_max=400):
        """Finite-T static structure factor with static local field G: Matsubara terms l <= L, the rest as
        (1/2 pi T) int_{nu_L + pi T}^inf chi d nu (midpoint rule, relative error ~ (1/L)^2 / 24)."""
        q = np.atleast_1d(np.asarray(q, np.float64))
        if mu is None:
            mu = beam._compton_fd_mu(n, T)
        kF = (3.0 * math.pi ** 2 * n) ** (1.0 / 3.0)
        kmax = math.sqrt(2.0 * max(mu, 0.0) + 80.0 * T)
        wp = math.sqrt(4.0 * math.pi * n)
        Gq = np.broadcast_to(np.asarray(G, np.float64), q.shape)
        t, w = beam._compton_gl(n_tail)
        t = 0.5 * (t + 1.0)
        w = 0.5 * w
        out = np.zeros(q.size)
        for i, qq in enumerate(q):
            v = 4.0 * math.pi / (qq * qq)
            scale = 0.5 * qq * qq + qq * max(kmax, kF) + wp
            L = int(min(max(math.ceil(l_factor * scale / (2.0 * math.pi * T)), 32), l_max))
            nu = 2.0 * math.pi * T * np.arange(L + 1)
            c0 = beam._compton_chi0(qq, nu, T, mu, n_nodes)
            chi = c0 / (1.0 - v * (1.0 - Gq[i]) * c0)
            acc = chi[0] + 2.0 * np.sum(chi[1:])
            a = 2.0 * math.pi * T * (L + 0.5)
            s = max(scale, a)
            nut = a + s * t / (1.0 - t)
            c0t = beam._compton_chi0(qq, nut, T, mu, n_nodes)
            acc += np.sum(c0t / (1.0 - v * (1.0 - Gq[i]) * c0t) * s * w / (1.0 - t) ** 2) / (math.pi * T)
            out[i] = -T / n * acc
        return out

    @staticmethod
    def _compton_heg_G(rs, x_c=0.5):
        """Static local field G(x = q/k_F) on a grid: inverted from S_QMC at T = 0 for x >= x_c (held at the
        last well-conditioned value, |dS/dG| > 1e-3, beyond), G(x_c) (x/x_c)^2 below.  Cached per rs."""
        from scipy.optimize import brentq
        rs = float(rs)
        key = ("cpt_hegG", round(rs, 6), float(x_c))
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        x = np.concatenate([np.linspace(0.02, 0.98, 49), np.linspace(1.0, 6.0, 101)])
        n = 3.0 / (4.0 * math.pi * rs ** 3)
        kF = (3.0 * math.pi ** 2 * n) ** (1.0 / 3.0)
        St = beam._compton_heg_S(x, rs)
        _, (nu, dnu, chi0) = beam._compton_heg_S_G0(x * kF, n, 0.0)
        vq = 4.0 * math.pi / (x * kF) ** 2
        G = np.full(x.size, np.nan)
        sens = np.zeros(x.size)

        def S_of(i, g):
            return -np.sum(chi0[i] / (1.0 - vq[i] * (1.0 - g) * chi0[i]) * dnu[i]) / (n * math.pi)
        for i in range(x.size):
            ghi = 1.0 + 0.999 / (vq[i] * abs(chi0[i, 0]))
            if (S_of(i, -20.0) - St[i]) * (S_of(i, ghi) - St[i]) > 0:
                continue
            G[i] = brentq(lambda g: S_of(i, g) - St[i], -20.0, ghi, xtol=1e-12, rtol=1e-12)
            sens[i] = (S_of(i, G[i] + 1e-4) - S_of(i, G[i] - 1e-4)) / 2e-4
        good = np.isfinite(G) & (np.abs(sens) > 1e-3) & (x >= x_c)
        idx = np.nonzero(good)[0]
        i_c, last = int(idx[0]), int(idx[-1])
        Gm = np.interp(x, x[good], G[good])
        Gm[x < x[i_c]] = G[i_c] * (x[x < x[i_c]] / x[i_c]) ** 2
        Gm[x > x[last]] = G[last]
        v = (x, Gm)
        beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_heg_S_T(k, rs, theta):
        """Static structure factor of the unpolarized gas, k = q / k_F, at theta = T / E_F (rs clipped to
        0.8-10 as the QMC fit; theta <= 1e-4: the QMC S).  Cached on a k grid per (rs, theta)."""
        k = np.asarray(k, dtype=np.float64)
        rs = float(np.clip(rs, 0.8, 10.0))
        if theta <= 1e-4:
            return beam._compton_heg_S(k, rs)
        th_c = 0.01                      # below: the correction at th_c times (theta / th_c)^2 (Sommerfeld order)
        key = ("cpt_hegST", round(rs, 5), float("%.5g" % max(theta, th_c)))
        v = beam._DB_CACHE.get(key)
        if v is None:
            xg = np.concatenate([np.linspace(0.01, 0.2, 12), np.linspace(0.23, 3.0, 90), np.linspace(3.1, 8.0, 50)])
            n = 3.0 / (4.0 * math.pi * rs ** 3)
            kF = (3.0 * math.pi ** 2 * n) ** (1.0 / 3.0)
            Gx, Gv = beam._compton_heg_G(rs)
            G = np.where(xg < Gx[0], Gv[0] * (xg / Gx[0]) ** 2, np.interp(xg, Gx, Gv))
            S0, _ = beam._compton_heg_S_G0(xg * kF, n, G)
            ST = beam._compton_heg_S_GT(xg * kF, n, max(float(theta), th_c) * 0.5 * kF * kF, G)
            d = ST - S0
            v = (xg, d)
            beam._DB_CACHE[key] = v
        xg, d = v
        if theta < th_c:
            d = d * (theta / th_c) ** 2
        dk = np.interp(k, xg, d, left=0.0, right=0.0)
        # below the grid: the plasmon limit S -> q^2 / 2 w_p coth(w_p / 2T) scales as the k^2 term
        lo = k < xg[0]
        if np.any(lo):
            dk = np.where(lo, d[0] * (k / xg[0]) ** 2, dk)
        return beam._compton_heg_S(k, rs) + dk

    @staticmethod
    def _compton_heg_profile_cdf(p, n, T):
        """2 int_0^p J dp of the ideal gas at T (Ha): J(pz) = T/(2 pi^2 n) ln(1 + exp((mu - pz^2/2)/T)), per
        electron (T = 0: 1.5 x - 0.5 x^3, x = p / p_F)."""
        p = np.asarray(p, np.float64)
        if T <= 0:
            return beam._compton_free_cdf(p, (3.0 * math.pi ** 2 * n) ** (1.0 / 3.0))
        mu = beam._compton_fd_mu(n, T)
        J = T / (2.0 * math.pi ** 2 * n) * np.logaddexp(0.0, (mu - 0.5 * p * p) / T)
        C = np.concatenate([[0.0], np.cumsum(0.5 * (J[1:] + J[:-1]) * np.diff(p))]) * 2.0
        return C / max(C[-1], 1e-300) if C[-1] > 0.999 else C
    # -------------------------------------------------------------------------
    # Condensed-matter state of a species at (atomic density, electron temperature): bound shells from the
    # relativistic atom (free, or in its Wigner-Seitz sphere for metals), thermal occupations of the full
    # bound shells (rigid bands, one chemical potential for all species), the conduction electrons plus the
    # thermally freed ones as the finite-T electron gas.  Totals anchored to Hubbell's S(x, Z).
    # -------------------------------------------------------------------------
    @staticmethod
    def _compton_cache_dir():
        d = os.environ.get("MOSAIC_COMPTON_CACHE") or os.path.join(os.path.expanduser("~"), ".mosaic_cache", "compton")
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            return None
        return d

    @staticmethod
    def _compton_state_poly(symbol, R=None, conduction=(), relativistic=True):
        """
        Occupation polynomials (_compton_wh_poly) of the bound shells of one species on the species q grid:
        relativistic (Dirac) or the nonrelativistic LDA atom; R (bohr) the Wigner-Seitz radius (bound shells
        confined, conduction shells excluded) or None (free atom, all shells).  Memory and disk cache.
        """
        Z = beam._compton_z(symbol)
        cond = tuple(sorted((int(a), int(b)) for a, b in conduction))
        Rk = None if R is None else round(float(R), 4)
        key = ("cpt_spoly", str(symbol), Rk, cond, bool(relativistic), beam._CPT_TABLE_VERSION)
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        import hashlib
        cdir = beam._compton_cache_dir()
        path = None
        if cdir is not None:
            path = os.path.join(cdir, "poly_" + hashlib.sha1(repr(key).encode()).hexdigest()[:20] + ".npz")
            if os.path.exists(path):
                try:
                    z = np.load(path, allow_pickle=False)
                    v = {"q_A": z["q_A"], "shells": [tuple(int(t) for t in s) for s in z["shells"]], "L": z["L"],
                         "Q": z["Q"], "f0": z["f0"], "eps": z["eps"]}
                    beam._DB_CACHE[key] = v
                    return v
                except Exception:
                    pass
        T = beam._compton_species_tables(symbol)
        if relativistic:
            at = beam._compton_dirac_atom(Z, R=Rk, conduction=cond)
            v = beam._compton_wh_poly(at, T["q_A"])
            v["eps"] = np.array([np.mean([o[4] for o in at["orbs"] if (o[0], o[1]) == s]) for s in v["shells"]])
        else:
            if R is not None:
                raise ValueError("the Wigner-Seitz atom is relativistic only")
            at = beam._compton_atom(Z)
            shells = [(s["n"], s["l"]) for s in at["shells"]]
            tab = beam._compton_radial_integrals(at)
            q = T["q_A"]
            ns = len(shells)
            L = np.ones((ns, q.size))
            Qm = np.zeros((ns, ns, q.size))
            f0 = np.zeros((ns, q.size))
            for a, (n_a, l_a) in enumerate(shells):
                g = 2 * (2 * l_a + 1)
                Raa = {k: np.interp(q, tab["q_A"], tab["R"][(a, a, k)]) for k in beam._compton_ks(l_a, l_a)}
                f0[a] = Raa[0]
                A = sum(2.0 * (2 * l_a + 1) ** 2 * (2 * k + 1) * beam._compton_w3j000_sq(l_a, k, l_a) * Raa[k] ** 2
                        for k in Raa)
                Dd = sum(2.0 * (2 * l_a + 1) ** 2 * (2 * k + 1) * beam._compton_w3j000_sq(l_a, k, l_a) * Raa[k] ** 2
                         * beam._compton_diag_msum(l_a, k) for k in Raa)
                L[a] -= (Dd - (A - Dd) / (g - 1.0)) / g
                Qm[a, a] += (A - Dd) / (g * (g - 1.0))
                for b in range(a + 1, ns):
                    l_b = shells[b][1]
                    gb = 2 * (2 * l_b + 1)
                    Aab = sum(2.0 * (2 * l_a + 1) * (2 * l_b + 1) * (2 * k + 1) * beam._compton_w3j000_sq(l_a, k, l_b)
                              * np.interp(q, tab["q_A"], tab["R"][(a, b, k)]) ** 2 for k in beam._compton_ks(l_a, l_b))
                    Qm[a, b] += Aab / (g * gb)
                    Qm[b, a] += Aab / (g * gb)
            v = {"q_A": q, "shells": shells, "L": L, "Q": Qm, "f0": f0,
                 "eps": np.array([s["eps"] for s in at["shells"]])}
        if path is not None:
            try:
                np.savez(path, q_A=v["q_A"], shells=np.array(v["shells"], dtype=np.int64), L=v["L"], Q=v["Q"],
                         f0=v["f0"], eps=v["eps"])
            except Exception:
                pass
        beam._DB_CACHE[key] = v
        return v

    @staticmethod
    def _compton_shell_levels(symbol, conduction_idx):
        """
        Bound shells for the thermal occupations: [(index, g, N_cold, E_top, E_bot, thermal)] in Ha from the
        cold Fermi level.  Noble-metal outer d shells: photoemission band edges (_CPT_D_BAND); others a sharp
        level at the occupation-weighted xraylib edge.  Only full shells deplete (a partly filled shell's band
        straddles E_F and keeps its count).
        """
        import xraylib
        Z = beam._compton_z(symbol)
        sh = beam._compton_configuration(Z)
        by_nl = {}
        for sid, nl in beam._CPT_XRL_NL.items():
            by_nl.setdefault(nl, []).append(sid)
        dmax = max((n for n, l, _ in sh if l == 2), default=None)
        out = []
        for i, (n, l, N) in enumerate(sh):
            if i in conduction_idx:
                continue
            g = 2 * (2 * l + 1)
            full = N >= g - 1e-9
            if str(symbol) in beam._CPT_D_BAND and l == 2 and n == dmax:
                top, bot = beam._CPT_D_BAND[str(symbol)]
                out.append((i, g, N, -top / beam._CPT_HARTREE_EV, -bot / beam._CPT_HARTREE_EV, full))
                continue
            U = []
            for sid in by_nl.get((n, l), []):
                try:
                    e = float(xraylib.EdgeEnergy(Z, sid)) * 1e3
                    o = float(xraylib.ElectronConfig(Z, sid))
                except Exception:
                    continue
                if e > 0 and o > 0:
                    U.append((e, o))
            if not U:
                out.append((i, g, N, 0.0, 0.0, False))
                continue
            Ub = sum(e * o for e, o in U) / sum(o for _, o in U) / beam._CPT_HARTREE_EV
            out.append((i, g, N, -Ub, -Ub, full))
        return out

    @staticmethod
    def _compton_band_occ(mu, T, Etop, Ebot):
        """Mean occupation per state of a rectangular band [Ebot, Etop] (sharp level when equal) at mu, T (Ha)."""
        if T <= 0:
            if Etop - Ebot < 1e-12:
                return 1.0 if Etop < mu else 0.0
            return float(np.clip((mu - Ebot) / (Etop - Ebot), 0.0, 1.0))
        if Etop - Ebot < 1e-9 * max(1.0, abs(Etop)):
            return float(np.exp(-np.logaddexp(0.0, (Etop - mu) / T)))
        return float(T / (Etop - Ebot) * (np.logaddexp(0.0, (mu - Ebot) / T) - np.logaddexp(0.0, (mu - Etop) / T)))

    @staticmethod
    def _compton_occupations(species, n_ion, T):
        """
        Thermal occupations of a metal or alloy: species [(fraction, Z_c, levels)], n_ion atoms / bohr^3, T (Ha).
        Conduction band: free-electron DOS from -E_F0 (E_F0 of the cold conduction density); one chemical
        potential from neutrality.  Returns mu (Ha from the cold E_F), [[(index, N)]] per species, free
        electrons Z_f per species, gas density n_e (bohr^-3).
        """
        from scipy.optimize import brentq
        n_c = sum(x * zc for x, zc, _ in species) * n_ion
        EF0 = 0.5 * (3.0 * math.pi ** 2 * n_c) ** (2.0 / 3.0) if n_c > 0 else 0.0
        cold = [[(i, N) for i, g, N, *_ in lv] for _, _, lv in species]
        if T <= 0 or n_c <= 0:
            return 0.0, cold, [zc for _, zc, _ in species], n_c
        total = sum(x * (zc + sum(t[2] for t in lv)) for x, zc, lv in species)

        def count(mu):
            c = beam._compton_fd_n(mu + EF0, T) / n_ion
            for x, zc, lv in species:
                for i, g, N, Et, Eb, th in lv:
                    c += x * (g * beam._compton_band_occ(mu, T, Et, Eb) if th else N)
            return c - total
        lo, hi = -EF0 - 50.0 * T - 1.0, 50.0 * T + 1.0
        while count(lo) > 0:
            lo = lo * 2.0 - 1.0
        while count(hi) < 0:
            hi = hi * 2.0 + 1.0
        mu = brentq(count, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=400)
        occ, zf = [], []
        for x, zc, lv in species:
            o = [(i, g * beam._compton_band_occ(mu, T, Et, Eb) if th else N) for i, g, N, Et, Eb, th in lv]
            occ.append(o)
            zf.append(zc + sum(t[2] for t in lv) - sum(v for _, v in o))
        return mu, occ, zf, n_ion * sum(x * z for (x, _, _), z in zip(species, zf))

    @staticmethod
    def _compton_ambient_radius(symbol):
        """Wigner-Seitz radius (bohr) of the element at its ambient density (xraylib ElementDensity)."""
        import xraylib
        Z = beam._compton_z(symbol)
        n_A3 = float(xraylib.ElementDensity(Z)) * 6.02214076e23 / float(xraylib.AtomicWeight(Z)) * 1e-24
        return (3.0 / (4.0 * math.pi * n_A3 * beam._CPT_BOHR_A ** 3)) ** (1.0 / 3.0)

    @staticmethod
    def _compton_state_S(symbol, q_A, occ=None, R=None, n_e=None, Z_f=0.0, T=0.0, relativistic=True, parts=False):
        """
        Incoherent function of one atom at q (1/A) in a condensed-matter state:
            S = S_hub (S_bound^model / S^LDA_free) + Z_f S_gas(q / k_F(n_e); rs, T / E_F)
        S_bound^model: bound shells (all shells but the conduction shells when Z_f > 0 or n_e given) of the
        relativistic free atom with occupations occ {index: N} (configuration index; default cold); with R
        (bohr) below the ambient Wigner-Seitz radius R_0 each shell times S_WS(R) / S_WS(R_0), the change of the
        shell in the Wigner-Seitz sphere (band-centre condition) from the ambient to the local volume (the free
        atom is held at and above R_0; DFT valence S of fcc Cu at 1x and 2x density within 2 %, where the
        sphere's own normalization misses the d tails by ~9 %).  S^LDA_free the nonrelativistic LDA free
        atom (the anchor of the shell split, as _compton_species_tables).  n_e bohr^-3, T Ha.
        relativistic False with R, occ None and T = 0: the free-atom shells of b76d99f.  parts: (S, S_bound,
        S_gas, {configuration index: S_shell}).
        """
        Tb = beam._compton_species_tables(symbol)
        q = np.asarray(q_A, dtype=np.float64)
        if not relativistic and R is None and occ is None and float(T) <= 0.0:
            # free-atom shells of b76d99f
            nv = float(n_e) / beam._CPT_BOHR_A ** 3 if (n_e is not None and Z_f > 0) else None
            S, bound, gas = beam._compton_species_S(symbol, q, nv, parts=True)
            if not parts:
                return S
            vi = set(Tb["valence"]) if nv is not None else set()
            return S, bound, gas, {i: np.interp(q, Tb["q_A"], v) for i, v in enumerate(Tb["S_shell"]) if i not in vi}
        sh = beam._compton_configuration(Tb["Z"])
        vi = set(Tb["valence"]) if (n_e is not None and Tb["valence"]) else set()
        cond = tuple((sh[i][0], sh[i][1]) for i in sorted(vi))
        poly = beam._compton_state_poly(symbol, None, (), relativistic)

        def occ_vec(pl):
            N_, c_ = [], []
            for (n_, l_) in pl["shells"]:
                i = [j for j, t in enumerate(sh) if (t[0], t[1]) == (n_, l_)][0]
                c_.append(i)
                N_.append(0.0 if i in vi else float((occ or {}).get(i, sh[i][2])))
            return N_, c_
        N, cidx = occ_vec(poly)
        S_sh = beam._compton_poly_S(poly, N)
        R0 = beam._compton_ambient_radius(symbol) if (R is not None and relativistic) else None
        if R0 is not None and float(R) < R0:
            # compression: each shell's change in the Wigner-Seitz sphere from R_0 to R
            pR = beam._compton_state_poly(symbol, float(R), cond, True)
            p0 = beam._compton_state_poly(symbol, R0, cond, True)
            NR, cR = occ_vec(pR)
            SR = dict(zip(cR, beam._compton_poly_S(pR, NR)))
            S0 = dict(zip(cR, beam._compton_poly_S(p0, NR)))
            for j, i in enumerate(cidx):
                if i in SR:
                    a, b = SR[i], S0[i]
                    ok = np.abs(b) > 1e-12 * max(float(np.max(np.abs(b))), 1e-300)
                    rat = np.where(ok, a / np.where(ok, b, 1.0), 1.0)
                    k0 = int(np.argmax(ok))
                    rat[:k0 + 1] = rat[k0 + 1] if rat.size > k0 + 1 else rat[k0]
                    S_sh[j] = S_sh[j] * rat
        anchor = Tb["S_hub"] / np.maximum(Tb["S_lda"], 1e-300)
        i_c = int(np.searchsorted(Tb["q_A"], 0.1))      # below q = 0.1 1/A Hubbell's S is extrapolated: hold the ratio
        anchor[:i_c] = anchor[i_c]
        S_shell = {i: np.interp(q, Tb["q_A"], anchor * v) for i, v in zip(cidx, S_sh) if i not in vi}
        bound = sum(S_shell.values()) if S_shell else np.zeros_like(q)
        gas = np.zeros_like(bound)
        if Z_f > 0 and n_e is not None and n_e > 0:
            kF_b = (3.0 * math.pi ** 2 * n_e) ** (1.0 / 3.0)
            rs = (3.0 / (4.0 * math.pi * n_e)) ** (1.0 / 3.0)
            gas = Z_f * beam._compton_heg_S_T(q * beam._CPT_BOHR_A / kF_b, rs, float(T) / (0.5 * kF_b * kF_b))
        S = bound + gas
        return (S, bound, gas, S_shell) if parts else S

    @staticmethod
    def _compton_energy(E_eV, cos2t):
        """Free-electron Compton energy (eV)."""
        return E_eV / (1.0 + E_eV / beam._CPT_MC2_EV * (1.0 - np.asarray(cos2t, dtype=np.float64)))

    @staticmethod
    def _compton_kn(E_eV, Ep_eV, P):
        """
        Klein-Nishina cross-section / r_e^2 of a free electron at rest, summed over final polarizations,
        for a beam whose Thomson factor at this direction is P (linear e: 1 - (e.n)^2; unpolarized
        (1 + cos^2 2theta)/2):  (E'/E)^2 [P + (E'/E + E/E' - 2)/2].
        """
        r = np.asarray(Ep_eV, dtype=np.float64) / float(E_eV)
        return r * r * (np.asarray(P, dtype=np.float64) + 0.5 * (r + 1.0 / r - 2.0))

    @staticmethod
    def _compton_sigma(symbol, E_eV, n_val_perA3=None, n_theta=721):
        """Incoherent cross-section of one atom (m^2), unpolarized beam: int dOmega r_e^2 KN S(q)."""
        th = np.linspace(0.0, np.pi, int(n_theta))
        c = np.cos(th)
        q = 4.0 * np.pi * np.sin(0.5 * th) * float(E_eV) / 12398.4198
        S = beam._compton_species_S(symbol, q, n_val_perA3)
        K = beam._compton_kn(E_eV, beam._compton_energy(E_eV, c), 0.5 * (1.0 + c * c))
        return float(beam._CPT_RE_M ** 2 * 2.0 * np.pi * np.trapezoid(K * S * np.sin(th), th))

    @staticmethod
    def _compton_species_profiles(symbol, p_max=100.0, n_p=4001):
        """
        Shell Compton profiles for the spectrum: [(nl index, electrons, U eV, p, C(p))], C = 2 int_0^p J dp
        per electron -> 1; xraylib (Biggs et al., Hartree-Fock) j-subshells, else the LDA orbital profile
        with U = -eps.  Cached.
        """
        import xraylib
        key = ("cpt_sprof", str(symbol), float(p_max), int(n_p))
        v = beam._DB_CACHE.get(key)
        if v is not None:
            return v
        Z = beam._compton_z(symbol)
        T = beam._compton_species_tables(symbol)
        p = np.linspace(0.0, float(p_max), int(n_p))
        pl, Jl, _ = beam._compton_orbital_profiles(Z, p_max=p_max, n_p=n_p)
        nl_index = {(s[0], s[1]): i for i, s in enumerate(T["shells"])}

        def cum(J):
            F = np.concatenate([[0.0], np.cumsum(0.5 * (J[1:] + J[:-1]) * np.diff(p))])
            return F / F[-1] if F[-1] > 0 else F
        out = []
        for sh, nl in beam._CPT_XRL_NL.items():
            try:
                occ = float(xraylib.ElectronConfig(Z, sh))
            except Exception:
                continue
            if occ <= 0 or nl not in nl_index:
                continue
            a = nl_index[nl]
            try:
                U = float(xraylib.EdgeEnergy(Z, sh)) * 1e3
            except Exception:
                U = -float(T["shells"][a][3]) * beam._CPT_HARTREE_EV
            try:
                J = np.array([xraylib.ComptonProfile_Partial(Z, sh, float(x_)) for x_ in p])
                if not np.all(np.isfinite(J)) or J.max() <= 0:
                    J = None
            except Exception:
                J = None
            if J is None:
                J = np.interp(p, pl, Jl[a])
            out.append((a, occ, max(U, 0.0), p, cum(J)))
        beam._DB_CACHE[key] = out
        return out

    @staticmethod
    def _compton_free_cdf(p, pF_au):
        """2 int_0^p J dp of the free-electron gas, J = 3/(4 pF) (1 - p^2/pF^2)."""
        x = np.clip(np.asarray(p, dtype=np.float64) / pF_au, 0.0, 1.0)
        return 1.5 * x - 0.5 * x ** 3

    @staticmethod
    def _compton_pz(E_eV, Ep_eV, cos2t):
        """Electron momentum projection p_z (a.u.) of the impulse approximation."""
        q = np.sqrt(np.maximum(E_eV ** 2 + Ep_eV ** 2 - 2.0 * E_eV * Ep_eV * cos2t, 1e-12))
        return (E_eV * Ep_eV * (1.0 - cos2t) - beam._CPT_MC2_EV * (E_eV - Ep_eV)) / (beam._CPT_ALPHA * beam._CPT_MC2_EV * q)

    @staticmethod
    def _compton_ia_weights(entries, E_eV, cos2t, nodes, edges=(), dE=2.0):
        """
        Hat weights (len(nodes), len(cos2t)) of the scattered energy E', normalized per angle, from the
        impulse approximation of each entry: ("bound", w, U, p, C) a shell of weight w (per angle), binding
        U (eV), cumulative profile C(p); ("gas", w, pF) a free-electron gas.  Each distribution is cut at
        E - E' > U (gas: E' < E), normalized to 1 and weighted by w.  sum_n w_n T(nodes_n) integrates an
        exit factor T linear between nodes (no node interval may span an edge).
        """
        c = np.atleast_1d(np.asarray(cos2t, dtype=np.float64)).reshape(-1, 1)
        nodes = np.asarray(nodes, dtype=np.float64)
        lo, hi = float(nodes[0]), float(nodes[-1])
        b = np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / dE)) + 1))
        ed = np.asarray([e for e in edges if lo + 1.0 < e < hi - 1.0], dtype=np.float64)
        if ed.size:
            b = np.unique(np.concatenate([b[np.min(np.abs(b[:, None] - ed[None, :]), axis=1) > 0.5], ed, [lo, hi]]))
        P = beam._compton_pz(E_eV, b[None, :], c)
        cdf = np.zeros_like(P)
        wsum = np.zeros(c.shape[0])
        for ent in entries:
            if ent[0] == "gas":
                _, w, pF = ent
                w = np.broadcast_to(np.asarray(w, np.float64), (c.shape[0],))
                pm = beam._compton_pz(E_eV, np.full((1, 1), E_eV), c)[:, 0]

                def C(x, pF=pF):
                    return 0.5 + 0.5 * np.sign(x) * beam._compton_free_cdf(np.abs(x), pF)
            else:
                _, w, U, pg, F = ent
                if U >= E_eV:
                    continue
                w = np.broadcast_to(np.asarray(w, np.float64), (c.shape[0],))
                pm = beam._compton_pz(E_eV, np.full((1, 1), E_eV - U), c)[:, 0]

                def C(x, pg=pg, F=F):
                    return 0.5 + 0.5 * np.sign(x) * np.interp(np.abs(x), pg, F)
            tot = C(pm)
            cdf += w[:, None] * C(np.minimum(P, pm[:, None])) / np.maximum(tot, 1e-300)[:, None]
            wsum += w
        cdf = np.maximum.accumulate(cdf, axis=1)
        mid = 0.5 * (b[1:] + b[:-1])
        k = np.clip(np.searchsorted(nodes, mid, side="right") - 1, 0, nodes.size - 2)
        f = (mid - nodes[k]) / (nodes[k + 1] - nodes[k])
        A = np.zeros((b.size - 1, nodes.size))
        r_ = np.arange(b.size - 1)
        A[r_, k] += 1.0 - f
        A[r_, k + 1] += f
        H = (np.diff(cdf, axis=1) @ A).T
        H[0] += cdf[:, 0]
        H[-1] += np.maximum(wsum - cdf[:, -1], 0.0)
        return H / np.maximum(wsum, 1e-300)[None, :]

    @staticmethod
    def _compton_energy_weights(symbol, E_eV, cos2t, nodes, q_A, n_val_perA3=None, edges=(), dE=2.0):
        """
        _compton_ia_weights for one species: each shell weighted by its share of S(q) (j-subshells by
        occupation); the conduction electrons of a metal as a free-electron gas at the given density.
        """
        qv = np.atleast_1d(np.asarray(q_A, dtype=np.float64))
        T = beam._compton_species_tables(symbol)
        S_sh = np.array([np.interp(qv, T["q_A"], s) for s in T["S_shell"]])
        vi = set(T["valence"]) if n_val_perA3 is not None else set()
        prof = beam._compton_species_profiles(symbol)
        occ_nl = {}
        for a, occ, U, pg, F in prof:
            occ_nl[a] = occ_nl.get(a, 0.0) + occ
        ents = [("bound", S_sh[a] * (occ / occ_nl[a]), U, pg, F) for a, occ, U, pg, F in prof if a not in vi]
        if vi:
            _, _, Sv = beam._compton_species_S(symbol, qv, n_val_perA3, parts=True)
            pF = float(beam._compton_kF(n_val_perA3)[0]) * beam._CPT_BOHR_A
            ents.append(("gas", Sv, pF))
        return beam._compton_ia_weights(ents, E_eV, cos2t, nodes, edges=edges, dE=dE)

    def _sample_species_set(self, sample):
        """Sorted species labels present in the sample's chunks."""
        seen = set()
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            codes, labels = sample.load_chunk_species(cid, use_gpu=False, codes=True)
            codes = np.asarray(codes)
            if codes.size:
                seen.update(str(labels[int(c)]) for c in np.unique(codes))
        return sorted(seen)

    def _valence_density_grid(self, sample, stage, ctx, nval, cell_A=15.0, max_cells=20_000_000):
        """
        Conduction-electron density (1/A^3) on a grid along the beam (depth) and the beam-grid axes e1, e2:
        the atoms' conduction electrons (nval {species: electrons}) per cell.  Periodic samples wrap e1, e2
        on cells that divide the transverse period and split [s_min, s_max] evenly in depth.  Every cell takes
        the mean of the filled cells (>= half the median count; cells partly outside the sample excluded) of
        its 3 x 3 x 3 neighbourhood.  Returns axes (rows k_hat, e1, e2), lo, cell (3,), shape, period, rho,
        full.
        """
        from scipy.ndimage import uniform_filter
        R, T = ctx["R"], ctx["T"]
        ax3 = np.stack([np.asarray(ctx["k_hat"], np.float64),
                        np.asarray(self._beam_e1, np.float64), np.asarray(self._beam_e2, np.float64)])
        chunks = range(1, int(sample.chunk_total or 0) + 1)
        periodic = bool(ctx["periodic"])
        if periodic:
            L1 = float(self._beam_Ny) * float(self._beam_du)
            L2 = float(self._beam_Nz) * float(self._beam_dv)
            s0, s1 = float(ctx["s_min_A"]), float(ctx["s_max_A"])
            lo = np.array([s0, 0.0, 0.0])
            span = np.array([max(s1 - s0, 1e-6), L1, L2])
            period = np.array([0.0, L1, L2])
        else:
            lo = np.full(3, np.inf)
            hi = np.full(3, -np.inf)
            for cid in chunks:
                u = (np.asarray(sample.load_chunk_positions(cid, use_gpu=False), dtype=np.float64) @ R.T + T) @ ax3.T
                if u.size:
                    lo = np.minimum(lo, u.min(axis=0))
                    hi = np.maximum(hi, u.max(axis=0))
            span = np.maximum(hi - lo, 1e-6)
            period = np.zeros(3)
        cellv = np.full(3, float(cell_A))
        while np.prod(np.ceil(span / cellv) + 1) > max_cells:
            cellv = cellv * 1.25
        if periodic:
            n = np.maximum(1, np.round(span / cellv)).astype(np.int64)
            cellv = span / n
        else:
            n = (np.ceil(span / cellv) + 1).astype(np.int64)
        shape = tuple(int(v) for v in n)
        cnt = np.zeros(int(np.prod(shape)), dtype=np.float64)
        for cid in chunks:
            u = (np.asarray(sample.load_chunk_positions(cid, use_gpu=False), dtype=np.float64) @ R.T + T) @ ax3.T - lo
            if periodic:
                u[:, 1] = np.mod(u[:, 1], period[1])
                u[:, 2] = np.mod(u[:, 2], period[2])
            codes, labels = sample.load_chunk_species(cid, use_gpu=False, codes=True)
            wl = np.array([float(nval.get(str(s), 0.0)) for s in labels], dtype=np.float64)
            w = wl[np.asarray(codes, dtype=np.int64)]
            idx = np.floor(u / cellv).astype(np.int64)
            for a in range(3):
                np.clip(idx[:, a], 0, shape[a] - 1, out=idx[:, a])
            cnt += np.bincount(np.ravel_multi_index(idx.T, shape), weights=w, minlength=cnt.size)
        cnt = cnt.reshape(shape)
        filled = cnt > 0
        thr = 0.5 * float(np.median(cnt[filled])) if filled.any() else 0.0
        full = filled & (cnt >= thr)
        mode = ["constant", "wrap", "wrap"] if periodic else "constant"
        num = uniform_filter(np.where(full, cnt, 0.0), size=3, mode=mode) * 27.0
        den = uniform_filter(full.astype(np.float64), size=3, mode=mode) * 27.0
        # every cell: mean of the filled cells of its 3 x 3 x 3 neighbourhood (a single cell holds 7 or 8
        # lattice planes per axis depending on registry: +-7 % aliasing on crystals)
        own = np.where(den > 0.5, num / np.maximum(den, 1e-12), cnt)
        rho = own / float(np.prod(cellv))
        return {"axes": ax3, "lo": lo, "cell": cellv, "shape": shape, "period": period, "rho": rho,
                "full": full}

    @staticmethod
    def _compton_energy_weights_state(symbol, E_eV, cos2t, nodes, q_A, S_shell, Z_f=0.0, n_e=None, T=0.0,
                                      S_gas=None, edges=(), dE=2.0):
        """
        _compton_ia_weights for one species in a state of _compton_state_S: each bound shell weighted by its
        S (j-subshells by occupation), the gas (Z_f > 0) by S_gas with the ideal-gas profile at T (Ha).
        S_shell {configuration index: S on q_A}.
        """
        qv = np.atleast_1d(np.asarray(q_A, dtype=np.float64))
        prof = beam._compton_species_profiles(symbol)
        occ_nl = {}
        for a, occ, U, pg, F in prof:
            occ_nl[a] = occ_nl.get(a, 0.0) + occ
        ents = [("bound", np.asarray(S_shell[a]) * (occ / occ_nl[a]), U, pg, F) for a, occ, U, pg, F in prof
                if a in S_shell]
        if Z_f > 0 and n_e is not None and S_gas is not None:
            if T <= 0:
                ents.append(("gas", S_gas, (3.0 * math.pi ** 2 * n_e) ** (1.0 / 3.0)))
            else:
                kmax = math.sqrt(2.0 * max(beam._compton_fd_mu(n_e, T), 0.0) + 80.0 * T)
                pg = np.linspace(0.0, kmax, 2001)
                ents.append(("bound", S_gas, 0.0, pg, beam._compton_heg_profile_cdf(pg, n_e, T)))
        return beam._compton_ia_weights(ents, E_eV, cos2t, nodes, edges=edges, dE=dE)

    def _compton_temperature_range(self, sample, temp_fn, stride=7):
        """Per-atom temperatures (K) of a callable on sample-frame positions (A), every stride-th atom."""
        vals = []
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            pos = np.asarray(sample.load_chunk_positions(cid, use_gpu=False), dtype=np.float64)
            if pos.size:
                vals.append(np.asarray(temp_fn(pos[::stride]), dtype=np.float64).ravel())
        return np.concatenate(vals) if vals else np.zeros(0)

    def _compton_pair_bins(self, sample, stage, ctx, depth_bin_A=10.0, dgrid=None, class_rho=None, class_T=None,
                           temp_fn=None):
        """
        Products of the pass-1 beams per depth bin, species and class:
            W[s][c, p, b] = sum_j w_c(rho_j, T_j) Re(Psi_m(r_j) Psi_m'(r_j)^*),  p = (m, m'), m <= m',
        Psi_m = E_m exp(2 pi i G_m . r); rho_j the conduction-electron density at atom j (dgrid), T_j the
        temperature of temp_fn at its sample-frame position; c = i_rho n_T + i_T, w_c bilinear hat weights on
        log-spaced class_rho and class_T.  Weight-mean depth per bin from sum_m |Psi_m|^2.
        """
        cache = ctx["cache"]
        env_store, beam_info = cache["env_store"], cache["beam_info"]
        n_final, edges_A = int(cache["n_final"]), cache["edges_A"]
        M = len(beam_info)
        pairs = [(m, mp) for m in range(M) for mp in range(m, M)]
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        R, T = ctx["R"], ctx["T"]
        n0, lo0, hi0 = ctx["face"]
        db = float(depth_bin_A)
        nb = max(1, int(np.ceil((hi0 - lo0) / db)) + 1)
        nR = 1 if class_rho is None else len(class_rho)
        nT = 1 if class_T is None else len(class_T)
        nc = nR * nT
        G_g = cp.asarray(np.array([np.asarray(b["G"], np.float64) for b in beam_info]))
        n0_g = cp.asarray(n0)
        use_R = dgrid is not None and nR > 1
        use_T = temp_fn is not None and nT > 1
        if use_R:
            rho_g = cp.asarray(dgrid["rho"].ravel())
            ax_g = cp.asarray(dgrid["axes"])
            lo_g = cp.asarray(dgrid["lo"])
            cell_g = cp.asarray(dgrid["cell"])
            per = np.asarray(dgrid["period"], dtype=np.float64)
            shp = dgrid["shape"]
            l0, l1 = float(np.log(class_rho[0])), float(np.log(class_rho[-1]))
        if use_T:
            t0_, t1_ = float(np.log(class_T[0])), float(np.log(class_T[-1]))

        def hat(lv, a, b, n):
            t = cp.clip((lv - a) / (b - a) * (n - 1), 0.0, n - 1 - 1e-9)
            i = cp.floor(t).astype(cp.int64)
            return i, t - i
        acc = {}
        for cid in range(1, int(sample.chunk_total or 0) + 1):
            tbls = self._build_atom_table_for_multislice(
                sample, stage, edges_A, n_final, only_chunks=[cid], keep_order=True)
            if tbls is None:
                continue
            tbl = tbls[cid]
            spc = np.asarray(tbl["all_spc"]).astype(str)
            if spc.size == 0:
                continue
            amps = self._sample_envelopes_from_store(
                env_store, tbl, n_final, NyB, NzB, M, periodic=ctx["periodic"])
            pos = np.asarray(sample.load_chunk_positions(cid, use_gpu=False), dtype=np.float64)[tbl["order"]]
            pos_g = cp.asarray(pos @ R.T + T)
            if use_T:
                lt = cp.log(cp.maximum(cp.asarray(np.asarray(temp_fn(pos), dtype=np.float64).ravel()), 1e-6))
                iT0, fT = hat(lt, t0_, t1_, nT)
                del lt
            del pos
            psi = [amps[:, m].astype(cp.complex128) * cp.exp(2j * np.pi * (pos_g @ G_g[m])) for m in range(M)]
            del amps
            prods = [cp.real(psi[m] * cp.conj(psi[mp])) for m, mp in pairs]
            diag_tot = sum(prods[i] for i, (m, mp) in enumerate(pairs) if m == mp)
            d = pos_g @ n0_g
            b = cp.clip(cp.floor((d - lo0) / db).astype(cp.int64), 0, nb - 1)
            if use_R:
                u = pos_g @ ax_g.T - lo_g[None, :]
                for ax in (1, 2):
                    if per[ax] > 0:
                        u[:, ax] = cp.mod(u[:, ax], float(per[ax]))
                idx = cp.floor(u / cell_g[None, :]).astype(cp.int64)
                del u
                for ax in range(3):
                    idx[:, ax] = cp.clip(idx[:, ax], 0, shp[ax] - 1)
                flat = (idx[:, 0] * shp[1] + idx[:, 1]) * shp[2] + idx[:, 2]
                iR0, fR = hat(cp.log(cp.maximum(rho_g[flat], 1e-12)), l0, l1, nR)
                del idx, flat
            for s in np.unique(spc):
                ms = cp.asarray(np.nonzero(spc == s)[0])
                A = acc.setdefault(str(s), {"W": cp.zeros((nc, len(pairs), nb)), "D": cp.zeros(nb),
                                            "Wt": cp.zeros(nb), "n": 0, "nc": cp.zeros(nc)})
                bb = b[ms]
                A["Wt"] += cp.bincount(bb, weights=diag_tot[ms], minlength=nb)
                A["D"] += cp.bincount(bb, weights=diag_tot[ms] * d[ms], minlength=nb)
                A["n"] += int(ms.size)
                if nc == 1 or not (use_R or use_T):
                    for ip in range(len(pairs)):
                        A["W"][0, ip] += cp.bincount(bb, weights=prods[ip][ms], minlength=nb)
                    A["nc"][0] += ms.size
                    continue
                if use_R:
                    iRs, fRs = iR0[ms], fR[ms]
                if use_T:
                    iTs, fTs = iT0[ms], fT[ms]
                for cR in range(nR):
                    wR = (cp.where(iRs == cR, 1.0 - fRs, 0.0) + cp.where(iRs + 1 == cR, fRs, 0.0)) if use_R else None
                    if wR is not None and float(wR.sum()) == 0.0:
                        continue
                    for cT in range(nT):
                        wT = (cp.where(iTs == cT, 1.0 - fTs, 0.0) + cp.where(iTs + 1 == cT, fTs, 0.0)) if use_T else None
                        wc = wR if wT is None else (wT if wR is None else wR * wT)
                        if float(wc.sum()) == 0.0:
                            continue
                        c = cR * nT + cT
                        A["nc"][c] += float(wc.sum())
                        for ip in range(len(pairs)):
                            A["W"][c, ip] += cp.bincount(bb, weights=wc * prods[ip][ms], minlength=nb)
            del psi, prods, diag_tot, pos_g, d, b
            cp.get_default_memory_pool().free_all_blocks()
        centres = lo0 + (np.arange(nb) + 0.5) * db
        out = {}
        for s, A in acc.items():
            Wt, D = cp.asnumpy(A["Wt"]), cp.asnumpy(A["D"])
            out[s] = {"W": cp.asnumpy(A["W"]), "Wt": Wt, "n": A["n"], "n_class": cp.asnumpy(A["nc"]),
                      "dep": np.where(Wt > 0, D / np.where(Wt > 0, Wt, 1.0), centres)}
        return {"bins": out, "pairs": pairs, "nb": nb, "db": db, "centres": centres}

    def _exit_sum_rows(self, sample, stage, ctx, pts, spec, dep, W_rows, batch_directions=500_000):
        """sum_b W[r, b] |D(r_p, d_b)|^2 for every row r of W_rows (n_rows, nb), uncoupled exit (no
        Kossel branch); exit tables built once per direction batch.  Returns (n_rows, n)."""
        import types as _types
        if getattr(self, "_fluor_kern", None) is None:
            self._fluor_kern = cp.RawModule(code=self._FLUOR_SUM_SRC).get_function("fluor_depth_sum")
        kern = self._fluor_kern
        W_rows = np.ascontiguousarray(np.atleast_2d(np.asarray(W_rows, dtype=np.float64)))
        nr, nb = W_rows.shape
        dep_g = cp.asarray(np.asarray(dep, dtype=np.float64))
        S_g = cp.asarray(np.zeros((1, nb, 2)))
        Wg = [cp.asarray(W_rows[i]) for i in range(nr)]
        sp = dict(spec, faces=[ctx["face"]], kossel=[], kossel_ranks=1)
        n = pts.shape[1]
        out = np.zeros((nr, n), dtype=np.float64)
        bd = int(batch_directions)
        blk = 128
        for a in range(0, n, bd):
            z = min(n, a + bd)
            sub = _types.SimpleNamespace(pixel_coordinates=pts[:, a:z])
            tb = self._outgoing_wave_tables(sample, stage, sub, [], ctx["periodic"], ctx["s_min_A"],
                                            ctx["s_max_A"], ctx["kernel_radius"], dict(sp, pol="sigma"))
            tab, kidx = self._fluor_direction_table(tb, [], 0)
            tab_g, kidx_g = cp.asarray(tab), cp.asarray(kidx)
            for i in range(nr):
                o_g = cp.zeros(tab.shape[0], dtype=cp.float64)
                kern(((tab.shape[0] + blk - 1) // blk,), (blk,),
                     (np.int32(tab.shape[0]), np.int32(nb), dep_g, Wg[i], S_g, tab_g, kidx_g, o_g))
                out[i, a:z] = cp.asnumpy(o_g)
            del tb, tab, kidx, tab_g, kidx_g
        return out

    def scattering_compton(self, sample, detector, stage, polarization=None, S_table=None,
                           pass1_cache=None, faces="auto", depth_bin_A=10.0, n_energy_groups=16,
                           shifted_exit=True, energy_profile=True, profile_step=0.02,
                           supersample=1, far_field_centre=None,
                           batch_directions=500_000, info=None, model="atomistic",
                           valence_gas="auto", density_cell_A=15.0, n_density_classes=6,
                           exit_attenuation="total", incident_attenuation=True, temperature_K=None,
                           n_temperature_classes=6, relativistic=True, confinement="auto",
                           thermal_ionization=True, **kwargs):
        """
        Compton (incoherent) scattering per pixel (m^2/sr, the units of |psi|^2).

        model "atomistic" (default), per atom j and pass-1 beams m, m' (_compton_ methods):
            I(p) = r_e^2 sum_j sum_{m,m'} Re[Psi_m(r_j) Psi_m'(r_j)^*] K_mm'(p) S_j(q_m, q_m') X_j(p, E')
        Psi_m = E_m exp(2 pi i G_m . r_j), q_m = k (r_hat - k_hat_m) the momentum transfer from beam m.
          S_j(q_m)       incoherent function of atom j in its local state (_compton_state_S): Hubbell's
                         Hartree-Fock totals (shell split and corrections from Kohn-Sham atoms): bound
                         shells of the relativistic atom (relativistic); in metals compressed below the
                         ambient volume each shell changes as in the Wigner-Seitz sphere (confinement
                         "auto": the valence_gas species); conduction electrons (valence_gas) plus the
                         electrons freed from full bound shells at the electron temperature
                         (thermal_ionization, rigid bands, one chemical potential) as the electron gas at
                         the local density and temperature (QMC S at T = 0, finite-T Lindhard with a static
                         local field).  Local density:
                         cells of density_cell_A, n_density_classes log-spaced classes; temperature_K: None
                         (cold), kelvin, or a callable of sample-frame positions (A, (n, 3)) giving kelvin
                         per atom (n_temperature_classes log-spaced classes); bilinear class weights.
          S_j(q_m, q_m') standing-wave cross terms of the bound shells (free atom, scaled by the state's
                         bound S at sqrt(q_m q_m'); the gas adds none).
          K_m            Klein-Nishina factor of beam m with its polarization (None: P = 1, as the
                         kernels), K_mm' = sqrt(K_m K_m').
          X_j            exit through the averaged crystal at E': impulse-approximation spectrum per
                         shell (binding cutoffs; the gas with its profile at the temperature), exit
                         absorption from photoabsorption plus incoherent scattering (exit_attenuation
                         "total"; "photo": f'' only).
        incident_attenuation: a pass 1 run here adds the incoherent losses to Im chi_0
        (diffuse_absorption incoherent); with a given pass1_cache it is recorded only.
        valence_gas: "auto" (metals, when every species is one), True (metal species), False, or
        {species: bool}.  relativistic False, confinement False, thermal_ionization False and
        temperature_K None give the free-atom shells of b76d99f.
        model "independent": the free-atom layer of 7147007 (Hubbell S at the incident-beam angle,
        |Psi|^2 excitation, Klein-Nishina for an unpolarized beam times P).
        """
        if str(model).lower() in ("independent", "v1", "free"):
            return self._scattering_compton_v1(
                sample, detector, stage, polarization=polarization, S_table=S_table, pass1_cache=pass1_cache,
                faces=faces, depth_bin_A=depth_bin_A, n_energy_groups=n_energy_groups,
                shifted_exit=shifted_exit, energy_profile=energy_profile, profile_step=profile_step,
                supersample=supersample, far_field_centre=far_field_centre,
                batch_directions=batch_directions, info=info, **kwargs)
        import time as _time
        kw = dict(kwargs)
        own_pass1 = not (isinstance(pass1_cache, dict) and "env_store" in pass1_cache)
        if incident_attenuation and own_pass1:
            da = kw.get("diffuse_absorption")
            if da is None or da is False:
                kw["diffuse_absorption"] = {"elastic": False, "incoherent": True}
            elif isinstance(da, dict):
                kw["diffuse_absorption"] = dict(da, incoherent=True)
            elif isinstance(da, str):
                kw["diffuse_absorption"] = {"incoherent": True}
        ctx = self._pass1_context(sample, detector, stage, pass1_cache, faces, kw)
        t0 = _time.time()
        try:
            cache = ctx["cache"]
            beam_info = cache["beam_info"]
            M = len(beam_info)
            E = float(self._energy)
            lam_A = float(self._wavelength) * 1e10
            k = 2.0 * np.pi / lam_A
            k_hat = ctx["k_hat"]
            khat = []
            for b in beam_info:
                v = k * k_hat + 2.0 * np.pi * np.asarray(b["G"], dtype=np.float64)
                khat.append(v / np.linalg.norm(v))
            species = self._sample_species_set(sample)
            if isinstance(valence_gas, dict):
                gas_sp = {s: bool(valence_gas.get(s, False)) and bool(self._compton_valence_shells(s)) for s in species}
            elif valence_gas == "auto":
                allm = all(s in self._CPT_METALS for s in species)
                gas_sp = {s: allm and bool(self._compton_valence_shells(s)) for s in species}
            else:
                gas_sp = {s: bool(valence_gas) and bool(self._compton_valence_shells(s)) for s in species}
            use_gas = any(gas_sp.values())
            conf_sp = {s: (gas_sp[s] if confinement == "auto" else bool(confinement) and gas_sp[s]) for s in species}
            dgrid, class_rho = None, None
            nval = {s: (self._compton_species_tables(s)["n_val"] if gas_sp[s] else 0.0) for s in species}
            if use_gas:
                dgrid = self._valence_density_grid(sample, stage, ctx, nval, density_cell_A)
                rv = dgrid["rho"][dgrid["full"]]
                rv = rv[rv > 0]
                lo_r, hi_r = float(np.percentile(rv, 0.1)), float(np.percentile(rv, 99.9))
                if hi_r / lo_r - 1.0 < 0.02 or int(n_density_classes) < 2:
                    class_rho = np.array([float(np.mean(rv))])
                else:
                    class_rho = np.exp(np.linspace(np.log(lo_r), np.log(hi_r), int(n_density_classes)))
            temp_fn, class_T = None, None
            if temperature_K is not None and use_gas:
                if callable(temperature_K):
                    tv = self._compton_temperature_range(sample, temperature_K)
                    tv = tv[tv > 0]
                    lo_t, hi_t = float(np.percentile(tv, 0.1)), float(np.percentile(tv, 99.9))
                    if hi_t / lo_t - 1.0 < 0.02 or int(n_temperature_classes) < 2:
                        class_T = np.array([float(np.mean(tv))])
                    else:
                        temp_fn = temperature_K
                        class_T = np.exp(np.linspace(np.log(lo_t), np.log(hi_t), int(n_temperature_classes)))
                else:
                    class_T = np.array([float(temperature_K)])
            pb = self._compton_pair_bins(sample, stage, ctx, depth_bin_A, dgrid, class_rho, class_T, temp_fn)
            bins, pairs = pb["bins"], pb["pairs"]
            nR = 1 if class_rho is None else len(class_rho)
            nT = 1 if class_T is None else len(class_T)
            nc = nR * nT
            n_tot = float(sum(b["n"] for b in bins.values()))
            frac = {s: b["n"] / n_tot for s, b in bins.items()}
            # class states: occupations (one chemical potential), Wigner-Seitz radius, gas density, temperature
            Zc = {s: (self._compton_species_tables(s)["n_val"] if gas_sp.get(s, False) else 0.0) for s in bins}
            Zc_mean = sum(frac[s] * Zc[s] for s in bins)
            lv = {s: (self._compton_shell_levels(s, set(self._compton_species_tables(s)["valence"]))
                      if (gas_sp.get(s, False) and thermal_ionization) else None) for s in bins}
            qg = self._compton_species_tables(sorted(bins)[0])["q_A"]
            states = {}
            for iR in range(nR):
                for iT in range(nT):
                    c = iR * nT + iT
                    T_ha = 0.0 if class_T is None else float(class_T[iT]) * self._CPT_K_HA
                    occ_s, zf_s, n_e, R_ws = {}, {}, None, None
                    if use_gas:
                        n_ion_b = float(class_rho[iR]) / max(Zc_mean, 1e-300) * self._CPT_BOHR_A ** 3
                        R_ws = (3.0 / (4.0 * np.pi * n_ion_b)) ** (1.0 / 3.0)
                        spl = [s for s in bins if gas_sp.get(s, False)]
                        sp_list = [(frac[s], Zc[s], lv[s] if lv[s] is not None else []) for s in spl]
                        mu, occ, zf, n_e = self._compton_occupations(sp_list, n_ion_b, T_ha if thermal_ionization else 0.0)
                        if not thermal_ionization:
                            n_e = n_ion_b * Zc_mean
                        for s, o, z in zip(spl, occ, zf):
                            occ_s[s] = dict(o)
                            zf_s[s] = z
                    for s in bins:
                        g = gas_sp.get(s, False)
                        S, Sb, Sg, Ssh = self._compton_state_S(
                            s, qg, occ=(occ_s.get(s) if (thermal_ionization and T_ha > 0) else None),
                            R=(R_ws if conf_sp.get(s, False) else None),
                            n_e=(n_e if g else None), Z_f=(zf_s.get(s, 0.0) if g else 0.0), T=T_ha,
                            relativistic=relativistic, parts=True)
                        states[(s, c)] = {"S": S, "S_bound": Sb, "S_gas": Sg, "S_shell": Ssh,
                                          "Z_f": zf_s.get(s, 0.0) if g else 0.0, "n_e": n_e if g else None,
                                          "T": T_ha, "R_ws": R_ws if conf_sp.get(s, False) else None}
            # bound S of the free atom (b76d99f shells), the reference of the off-diagonal scaling
            ref_bound = {}
            for s in bins:
                if gas_sp.get(s, False):
                    ref_bound[s] = self._compton_species_S(s, qg, float(class_rho[0]), parts=True)[1]
                else:
                    ref_bound[s] = self._compton_species_S(s, qg)
            pts, Ny, Nz, ns = self._detector_points(detector, supersample)
            centre = (k_hat * 0.5 * (ctx["s_min_A"] + ctx["s_max_A"]) if far_field_centre is None
                      else np.asarray(far_field_centre, dtype=np.float64))
            rel = pts - centre[:, None]
            r_hat = rel / np.linalg.norm(rel, axis=0, keepdims=True)
            npx = r_hat.shape[1]
            c2 = [np.clip(khat[m] @ r_hat, -1.0, 1.0) for m in range(M)]
            q = [k * np.sqrt(np.maximum(2.0 * (1.0 - c2[m]), 0.0)) for m in range(M)]
            Ec = [self._compton_energy(E, c2[m]) for m in range(M)]
            # Thomson polarization factor per beam: the beam's linear polarization projected normal to k_m
            if polarization is None or polarization is False:
                P = [np.ones(npx) for _ in range(M)]
            elif str(polarization).lower() == "unpolarized":
                P = [0.5 * (1.0 + c2[m] ** 2) for m in range(M)]
            else:
                p_deg, ex, ey, ez = self._polarization_state()
                e0 = np.array([ex, ey, ez], dtype=np.float64)
                P = []
                for m in range(M):
                    em = e0 - (e0 @ khat[m]) * khat[m]
                    em = em / max(np.linalg.norm(em), 1e-30)
                    er = em @ r_hat
                    P.append((1.0 - p_deg) * 0.5 * (1.0 + c2[m] ** 2) + p_deg * (1.0 - er * er))
            K = [self._compton_kn(E, Ec[m], P[m]) for m in range(M)]
            # incoherent functions per (species, class, pair), times K and the pair factor
            base = {}
            for s in bins:
                for c in range(nc):
                    st = states[(s, c)]
                    for ip, (m, mp) in enumerate(pairs):
                        if m == mp:
                            S = np.interp(q[m], qg, st["S"])
                            fac = 1.0
                            Kp = K[m]
                        else:
                            qa, qb = q[m], q[mp]
                            va = r_hat - khat[m][:, None]
                            vb = r_hat - khat[mp][:, None]
                            cosg = np.sum(va * vb, axis=0) / np.maximum(
                                np.linalg.norm(va, axis=0) * np.linalg.norm(vb, axis=0), 1e-30)
                            G = k * float(np.linalg.norm(khat[mp] - khat[m]))
                            qm_ = np.sqrt(qa * qb)
                            scale = np.interp(qm_, qg, st["S_bound"]) / np.maximum(np.interp(qm_, qg, ref_bound[s]), 1e-300)
                            S = self._compton_species_offdiag(s, qa, qb, cosg, G,
                                                              include_valence=not gas_sp.get(s, False)) * scale
                            fac = 2.0
                            Kp = np.sqrt(K[m] * K[mp])
                        if S_table is not None and s in S_table:
                            xs, Ss = (np.asarray(v, dtype=np.float64) for v in S_table[s])
                            qq = q[m] if m == mp else np.sqrt(q[m] * q[mp])
                            S = S * np.interp(qq / (4.0 * np.pi), xs, Ss) / np.maximum(self._compton_species_S(s, qq), 1e-300)
                        base[(s, c, ip)] = fac * Kp * S
            # energy nodes and per-shell weights on an angle grid
            ed_all = sorted({float(e) for s in bins for e in self._edge_energies_eV(s)})
            c_lo = float(min(np.min(v) for v in c2))
            c_hi = float(max(np.max(v) for v in c2))
            cg = np.cos(np.linspace(np.arccos(c_lo), np.arccos(c_hi), 512))
            qgr = k * np.sqrt(np.maximum(2.0 * (1.0 - cg), 0.0))
            if not shifted_exit:
                nodes = np.array([E])
            else:
                nodes = self._compton_nodes(E, c_lo, ed_all, float(profile_step))
            H = {}
            for s in bins:
                for c in range(nc):
                    st = states[(s, c)]
                    if not shifted_exit:
                        h = np.ones((1, cg.size))
                    elif not energy_profile:
                        h = self._compton_node_weights([], E, cg, nodes, ed_all)
                    else:
                        h = self._compton_energy_weights_state(
                            s, E, cg, nodes, qgr, {i: np.interp(qgr, qg, v) for i, v in st["S_shell"].items()},
                            Z_f=st["Z_f"], n_e=st["n_e"], T=st["T"],
                            S_gas=np.interp(qgr, qg, st["S_gas"]) if st["Z_f"] > 0 else None, edges=ed_all)
                    low = h < 1e-5
                    moved = np.sum(np.where(low, h, 0.0), axis=0)
                    h[low] = 0.0
                    h[np.argmax(h, axis=0), np.arange(h.shape[1])] += moved
                    H[(s, c)] = h
            chi0_in = self._averaged_chi(sample, stage, ctx["s_min_A"], ctx["s_max_A"], [],
                                         ctx["kernel_radius"], ctx["periodic"], cache=ctx["cache"])[0]

            def _F(e, inc):
                f = self._species_factors(list(frac), np.zeros(1), e)
                val = sum(frac[s] * complex(f[s][0]) for s in frac)
                if inc:
                    lam_m = 12398.4198 / float(e) * 1e-10
                    val -= 1j * sum(frac[s] * self._compton_sigma(s, float(e)) / (2.0 * self._CPT_RE_M * lam_m)
                                    for s in frac)
                return val

            F_in = _F(E, False)
            inc_exit = str(exit_attenuation).lower() == "total"
            total = np.zeros(npx)
            n_rows = 0
            for n_i, En in enumerate(nodes):
                hn = {(s, c, m): np.interp(c2[m], cg, H[(s, c)][n_i])
                      for s in bins for c in range(nc) for m in range(M)}
                act = np.zeros(npx, dtype=bool)
                for v in hn.values():
                    act |= v > 0.0
                idx = np.nonzero(act)[0]
                if idx.size == 0:
                    continue
                chi0_g = chi0_in * (E / En) ** 2 * _F(En, inc_exit) / F_in
                spec = {"chi0": chi0_g, "energy_eV": float(En), "fresnel": True, "far_field_centre": centre}
                for s, bs in bins.items():
                    rows, coefs = [], []
                    for c in range(nc):
                        for ip, (m, mp) in enumerate(pairs):
                            w = bs["W"][c, ip]
                            if not np.any(w):
                                continue
                            h = hn[(s, c, m)] if m == mp else 0.5 * (hn[(s, c, m)] + hn[(s, c, mp)])
                            rows.append(w)
                            coefs.append(base[(s, c, ip)][idx] * h[idx])
                    if not rows:
                        continue
                    X = self._exit_sum_rows(sample, stage, ctx, pts[:, idx], spec, bs["dep"], np.array(rows),
                                            batch_directions=batch_directions)
                    total[idx] += np.sum(np.array(coefs) * X, axis=0)
                    n_rows += len(rows)
            I = self._CPT_RE_M ** 2 * total
            if info is not None:
                info.update({"model": "atomistic", "M": M, "pairs": pairs, "n_atoms": n_tot,
                             "species": species, "valence_gas": {s: bool(v) for s, v in gas_sp.items()},
                             "confinement": {s: bool(v) for s, v in conf_sp.items()},
                             "relativistic": bool(relativistic), "thermal_ionization": bool(thermal_ionization),
                             "class_rho_perA3": None if class_rho is None else [float(v) for v in class_rho],
                             "class_rs_bohr": (None if class_rho is None else
                                               [float(self._compton_kF(v)[1]) for v in class_rho]),
                             "class_T_K": None if class_T is None else [float(v) for v in class_T],
                             "class_atoms": {s: [float(v) for v in b["n_class"]] for s, b in bins.items()},
                             "class_Z_f": {s: [float(states[(s, c)]["Z_f"]) for c in range(nc)] for s in bins},
                             "class_n_e_perA3": [None if states[(sorted(bins)[0], c)]["n_e"] is None else
                                                 float(states[(sorted(bins)[0], c)]["n_e"]) / self._CPT_BOHR_A ** 3
                                                 for c in range(nc)],
                             "density_cell_A": None if dgrid is None else [float(v) for v in dgrid["cell"]],
                             "chi0_beam": [float(np.real(chi0_in)), float(np.imag(chi0_in))],
                             "face": [list(map(float, ctx["face"][0])), float(ctx["face"][1]), float(ctx["face"][2])],
                             "energy_nodes": int(len(nodes)), "exit_rows": int(n_rows),
                             "exit_attenuation": "total" if inc_exit else "photo",
                             "incident_attenuation": bool(incident_attenuation) if own_pass1 else "from pass1_cache",
                             "t_pass1_s": ctx["t_pass1_s"], "t_s": _time.time() - t0})
            return I.reshape(-1, ns * ns).mean(axis=1).reshape(Nz, Ny)
        finally:
            if ctx["own_cache"]:
                self.release_pass1_cache(ctx["cache"])

    def _scattering_compton_v1(self, sample, detector, stage, polarization=None, S_table=None,
                           pass1_cache=None, faces="auto", depth_bin_A=10.0, n_energy_groups=16,
                           shifted_exit=True, energy_profile=True, profile_step=0.02,
                           supersample=1, far_field_centre=None,
                           batch_directions=500_000, info=None, **kwargs):
        """
        Compton scattering per pixel (m^2/sr), independent atoms:
            r_e^2 S(x, Z) R(2theta) P,  x = sin(theta) / lambda,
        S the incoherent scattering function (xraylib SF_Compt, or S_table
        {species: (x, S)}), R = (E_C/E)^2 (E_C/E + E/E_C - sin^2 2theta) /
        (1 + cos^2 2theta) the Klein-Nishina factor relative to Thomson,
        E_C = E / (1 + E (1 - cos 2theta) / m c^2), P the polarization factor
        (None: 1).  Times the pass-1 excitation per depth with the exit
        absorption at the scattered energy E', chi_0(E') scaled from the
        deposited chi_0 by lambda^2 and the species' f0(0) + f' - i f'' with
        sharp edges.  The detector integrates over energy.
        energy_profile=True: E' Doppler-broadened as in the impulse
        approximation (_compton_node_weights; xraylib shell profiles J_i and
        binding energies U_i, only E - E' > U_i), the distribution normalised
        per direction (S keeps the total); the exit factor interpolated
        linearly in E' between nodes <= profile_step * E apart, split at the
        absorption edges.  Species without shell data scatter at E_C.
        energy_profile=False: at E_C, pixels grouped in n_energy_groups
        energies split at the edges.
        shifted_exit=False absorbs on the way out at the beam energy instead.
        """
        import time as _time
        ctx = self._pass1_context(sample, detector, stage, pass1_cache, faces, kwargs)
        t0 = _time.time()
        try:
            dbins = self._depth_bins(sample, stage, ctx, None, None, depth_bin_A, True)
            bins = dbins["bins"]
            n_tot = float(sum(b["n"] for b in bins.values()))
            frac = {s: b["n"] / n_tot for s, b in bins.items()}
            pts, Ny, Nz, ns = self._detector_points(detector, supersample)
            centre = (ctx["k_hat"] * 0.5 * (ctx["s_min_A"] + ctx["s_max_A"]) if far_field_centre is None
                      else np.asarray(far_field_centre, dtype=np.float64))
            rel = pts - centre[:, None]
            r_hat = rel / np.linalg.norm(rel, axis=0, keepdims=True)
            c2 = np.clip(ctx["k_hat"] @ r_hat, -1.0, 1.0)
            E = float(self._energy)
            mc2 = 510998.95
            Ep = E / (1.0 + E / mc2 * (1.0 - c2))
            lam_A = float(self._wavelength) * 1e10
            x = np.sqrt(np.maximum(0.5 * (1.0 - c2), 0.0)) / lam_A
            rKN = (Ep / E) ** 2 * (Ep / E + E / Ep - (1.0 - c2 * c2)) / (1.0 + c2 * c2)
            pol = self._incoherent_polarization(r_hat, polarization)
            S = {}
            for s in frac:
                if S_table is not None and s in S_table:
                    xs, Ss = (np.asarray(v, dtype=np.float64) for v in S_table[s])
                else:
                    import xraylib
                    Z = xraylib.SymbolToAtomicNumber(s)
                    xs = np.linspace(1e-3, max(float(x.max()), 2e-3) * 1.01, 2000)   # xraylib: x >= 1e-3
                    Ss = np.array([xraylib.SF_Compt(Z, float(v)) for v in xs])
                    xs, Ss = np.concatenate([[0.0], xs]), np.concatenate([[0.0], Ss])
                S[s] = np.interp(x, xs, Ss)
            chi0_in = self._averaged_chi(sample, stage, ctx["s_min_A"], ctx["s_max_A"], [],
                                         ctx["kernel_radius"], ctx["periodic"], cache=ctx["cache"])[0]

            def _F(e):
                f = self._species_factors(list(frac), np.zeros(1), e)
                return sum(frac[s] * complex(f[s][0]) for s in frac)

            F_in = _F(E)
            total = np.zeros(Ep.size)
            prof = bool(shifted_exit and energy_profile)
            if prof:
                ed_all = sorted({float(e) for s in frac for e in self._edge_energies_eV(s)})
                th = np.arccos(c2)
                cg = np.cos(np.linspace(float(th.max()), float(th.min()), 1024))
                nodes = self._compton_nodes(E, float(cg[0]), ed_all, float(profile_step))
                H = {s: self._compton_node_weights(self._compton_shells(s), E, cg, nodes, ed_all)
                     for s in frac}
                for s in frac:      # nodes below 1e-5 of an angle's total: weight to its largest node
                    h = H[s]
                    low = h < 1e-5
                    moved = np.sum(np.where(low, h, 0.0), axis=0)
                    h[low] = 0.0
                    h[np.argmax(h, axis=0), np.arange(h.shape[1])] += moved
                n_eval = 0
                for n, En in enumerate(nodes):
                    hs = {s: np.interp(c2, cg, H[s][n]) for s in frac}
                    idx = np.nonzero(np.max(np.stack([hs[s] for s in frac]), axis=0) > 0.0)[0]
                    if idx.size == 0:
                        continue
                    n_eval += idx.size
                    chi0_g = chi0_in * (E / En) ** 2 * _F(En) / F_in
                    spec = {"chi0": chi0_g, "energy_eV": float(En), "fresnel": True, "far_field_centre": centre}
                    for s, b in bins.items():
                        v, _ = self._exit_sum(sample, stage, ctx, pts[:, idx], spec, b["dep"], b["W"],
                                              batch_directions=batch_directions)
                        total[idx] += S[s][idx] * hs[s][idx] * v
            else:
                edges = np.linspace(float(Ep.min()), float(Ep.max()) + 1e-6, int(n_energy_groups) + 1)
                cuts = [e for s in frac for e in self._edge_energies_eV(s) if Ep.min() < e < Ep.max()]
                edges = np.unique(np.concatenate([edges, np.asarray(cuts, dtype=np.float64)]))  # no group spans an edge
                grp = (np.clip(np.searchsorted(edges, Ep, side="right") - 1, 0, len(edges) - 2)
                       if shifted_exit else np.zeros(Ep.size, dtype=np.int64))
                for gi in np.unique(grp):
                    idx = np.nonzero(grp == gi)[0]
                    Eg = float(np.mean(Ep[idx])) if shifted_exit else E
                    chi0_g = chi0_in * (E / Eg) ** 2 * _F(Eg) / F_in
                    spec = {"chi0": chi0_g, "energy_eV": Eg, "fresnel": True, "far_field_centre": centre}
                    for s, b in bins.items():
                        v, _ = self._exit_sum(sample, stage, ctx, pts[:, idx], spec, b["dep"], b["W"],
                                              batch_directions=batch_directions)
                        total[idx] += S[s][idx] * v
            r_e_m = 2.81794092e-15
            I = r_e_m ** 2 * rKN * pol * total
            if info is not None:
                info.update({"E_prime_range_eV": [float(Ep.min()), float(Ep.max())], "n_atoms": n_tot,
                             "energy_profile": prof, "t_pass1_s": ctx["t_pass1_s"], "t_s": _time.time() - t0})
                if prof:
                    info.update({"profile_nodes_eV": [float(nodes[0]), float(nodes[-1]), int(nodes.size)],
                                 "profile_directions_per_pixel": n_eval / max(Ep.size, 1)})
                else:
                    info["n_energy_groups"] = int(len(np.unique(grp)))
            return I.reshape(-1, ns * ns).mean(axis=1).reshape(Nz, Ny)
        finally:
            if ctx["own_cache"]:
                self.release_pass1_cache(ctx["cache"])

    # -------------------------------------------------------------------------
    # Feature switches and the layered simulation.
    # -------------------------------------------------------------------------
    FEATURES = ("outgoing", "kossel", "diffuse_absorption", "debye_waller_sigma2", "extend_beams",
                "adaptive_beams", "thermal", "fluorescence", "tds_analytic", "compton")
    _KERNEL_FEATURES = ("outgoing", "kossel", "diffuse_absorption", "debye_waller_sigma2",
                        "extend_beams", "adaptive_beams")

    def set_features(self, **kw):
        """
        Switch the add-ons on top of the scattering kernels.  All are off by
        default; name=None or False switches one off, True switches a dict-type
        one on with its defaults.

            outgoing             exit wave (spec of _outgoing_wave_tables)
            kossel               Kossel branch of the exit wave: [g'] (1/A, lab)
            diffuse_absorption   optical potential of the sub-grid disorder
            debye_waller_sigma2  Debye-Waller scaling of the pass-1 maps (A^2)
            extend_beams         beam-set extension by a Born check
            adaptive_beams       beam set from the atoms: domain discovery, Born screen
                                 on the pass-1 envelopes, closure loop (ADAPTIVE_DEFAULTS)
            thermal              frozen-phonon average over the sample's thermal model
                                 (n_snapshots, seeds, pass1, tds_absorption)
            fluorescence         characteristic lines (atomic_fluorescence arguments)
            tds_analytic         lattice-dynamics TDS (scattering_tds_analytic arguments)
            compton              Compton scattering (scattering_compton arguments)

        atomic_scattering_dynamical reads the first six for its arguments left
        at None; simulate() runs all of them.
        """
        unknown = sorted(set(kw) - set(self.FEATURES))
        if unknown:
            raise KeyError(f"unknown features {unknown}; known: {self.FEATURES}")
        F = dict(getattr(self, "_features", None) or {})
        for k, v in kw.items():
            if v is None or v is False:
                F.pop(k, None)
            else:
                F[k] = {} if v is True else v
        self._features = F
        return dict(F)

    def get_features(self):
        """The switched-on features {name: spec}."""
        return dict(getattr(self, "_features", None) or {})

    def reset_features(self):
        """Switch every feature off."""
        self._features = {}

    def features_summary(self):
        """One line per feature: on (with its keys) or off."""
        F = self.get_features()
        rows = []
        for k in self.FEATURES:
            if k in F:
                v = F[k]
                desc = (", ".join(sorted(v)) if isinstance(v, dict) and v else
                        (f"{len(v)} entries" if isinstance(v, (list, tuple)) else repr(v)))
                rows.append(f"{k:20s} on   {desc}")
            else:
                rows.append(f"{k:20s} off")
        return "\n".join(rows)

    # -------------------------------------------------------------------------
    # Speed-up switches.  Each one has an exact (slower) alternative; the
    # approximations they make are held below a tolerance that the planners
    # check before every launch, falling back to the general kernel when they
    # cannot meet it.
    # -------------------------------------------------------------------------
    #: name -> (default, description)
    SPEEDUPS = {
        "fast_kinematic": (True, "kinematic pass on the specialised kernel mosaic_fast (else the general kernel)"),
        "fast_pass2": (True, "dynamical pass 2 on mosaic_fast_multi, any number of beams (else the general kernel)"),
        "lattice_prepass": (True, "exp(2 pi i g.r) once per atom in float64, g.r modulo one cycle, before the launch of either pass-2 kernel (else in the kernel from float32 g and positions)"),
        "chunk_factor": (True, "form factor x polarization once per (128-atom chunk, pixel), within tolerance (else per atom-pixel)"),
        "fit_adaptive_degree": (True, "mosaic_fast: lowest polynomial degree of the f0 fit that meets tolerance"),
        "fit_panel_hoist": (True, "mosaic_fast: fit panel chosen once per (chunk, pixel)"),
        "fit_fused": (True, "mosaic_fast: f0 + f' + i f'' and sqrt(P) as one fitted polynomial pair"),
        "local_origins": (None, "per-chunk origins for the |p - r| series: None automatic (R0 >= 1 mm), True, False"),
        "distance_series": (True, "series for |p - r| where it meets the phase tolerance at the closest pixel, else "
                                  "exact, chosen per run in both engines (False: exact always, general kernel only)"),
        "autotune": (True, "fast kernels: measured register blocking and block shape (else the first spill-free one)"),
        "domain_memo": (True, "adaptive beams: reuse the domain table of the same sample, stage and settings"),
        "chi_store": (True, "averaged-crystal chi (Kossel, fluorescence): lattice sums kept in pass1_cache across "
                            "lines, energies and layers"),
        "envelope_blocks": (True, "pass 2: stored envelopes gathered at the atoms in blocks of slices (else one "
                                  "slice at a time)"),
        "gpu_atom_table": (True, "atom tables (voxel indices, fractions, slice order) built on the GPU, bit-identical "
                                 "(else on the host; also when a chunk does not fit the device)"),
    }
    _SPEEDUP_ATTR = {"fast_kinematic": "_use_fast_kernel", "fast_pass2": "_fast_pass2",
                     "lattice_prepass": "_fast_prepass", "chunk_factor": "_fast_chunk_factor",
                     "local_origins": "_use_chunk_origins", "distance_series": "_distance_series",
                     "autotune": "_fast_autotune", "domain_memo": "_domain_memo_on",
                     "chi_store": "_chi_store_on", "envelope_blocks": "_envelope_blocks",
                     "gpu_atom_table": "_gpu_atom_table"}
    _SPEEDUP_FITOPT = {"fit_adaptive_degree": "adaptive_degree", "fit_panel_hoist": "panel_chunk",
                       "fit_fused": "fused"}

    def set_speedups(self, **kw):
        """
        Switch speed-ups on or off (see SPEEDUPS); None restores a default.
        chunk_factor applies to both fast kernels.

        Returns:
            dict: every switch and its current value.
        """
        unknown = sorted(set(kw) - set(self.SPEEDUPS))
        if unknown:
            raise KeyError(f"unknown speed-ups {unknown}; known: {sorted(self.SPEEDUPS)}")
        for name, v in kw.items():
            default = self.SPEEDUPS[name][0]
            if name == "local_origins":
                self._use_chunk_origins = None if (v is None or v == "auto") else bool(v)
                continue
            v = default if v is None else bool(v)
            if name in self._SPEEDUP_FITOPT or name == "chunk_factor":
                opts = dict(DEFAULT_OPTS, **(getattr(self, "_kernel_opts", None) or {}))
                opts[self._SPEEDUP_FITOPT.get(name, "factor")] = v
                self._kernel_opts = opts
            if name in self._SPEEDUP_ATTR:
                setattr(self, self._SPEEDUP_ATTR[name], v)
        return self.get_speedups()

    def get_speedups(self):
        """Every speed-up switch and its current value."""
        opts = dict(DEFAULT_OPTS, **(getattr(self, "_kernel_opts", None) or {}))
        out = {}
        for name, (default, _) in self.SPEEDUPS.items():
            if name in self._SPEEDUP_FITOPT:
                out[name] = bool(opts[self._SPEEDUP_FITOPT[name]])
            elif name == "local_origins":
                out[name] = getattr(self, "_use_chunk_origins", None)
            else:
                v = getattr(self, self._SPEEDUP_ATTR[name], default)
                out[name] = default if v is None else bool(v)
        return out

    def reset_speedups(self):
        """Every speed-up back to its default."""
        return self.set_speedups(**{k: None for k in self.SPEEDUPS})

    def speedups_summary(self):
        """One line per speed-up: on, off or auto, and what it does."""
        cur = self.get_speedups()
        return "\n".join(f"{k:20s} {('auto' if cur[k] is None else ('on' if cur[k] else 'off')):5s} {d}"
                         for k, (_, d) in self.SPEEDUPS.items())

    def simulate(self, sample, detector, stage, kernel="dynamical", features=None, pass1_cache=None,
                 include_elastic=True, **kwargs):
        """
        Scattering of the kernel plus the incoherent layers switched on, as
        separate maps (m^2/sr, (Nz, Ny)).

        Args:
            kernel: "dynamical" (atomic_scattering_dynamical) or "kinematic"
                (atomic_scattering_kinematic; the kernel-level features do not
                apply, the incoherent layers use an M = 1 pass 1).
            features (dict or None): overrides of set_features for this call
                ({name: spec, or None / False to switch off}).
            include_elastic (bool): False skips the kernel (incoherent layers
                only; elastic is zero).
            **kwargs: kernel arguments (M, g_vectors, use_gpu,
                periodic_transverse, ...).

        Returns:
            dict: elastic (|psi|^2, or the frozen-phonon mean), psi (None when
            averaged), layers {name: map}, total, features (as used), info.
        """
        import inspect
        F = self.get_features()
        for k, v in (features or {}).items():
            if k not in self.FEATURES:
                raise KeyError(f"unknown feature {k!r}")
            if v is None or v is False:
                F.pop(k, None)
            else:
                F[k] = {} if v is True else v
        kin = str(kernel).lower() == "kinematic"
        if kin and any(k in F for k in self._KERNEL_FEATURES):
            raise ValueError("kinematic kernel: features " + ", ".join(
                k for k in self._KERNEL_FEATURES if k in F) + " need the dynamical kernel")
        saved = getattr(self, "_features", None)
        self._features = F
        dyn_keys = set(inspect.signature(self.atomic_scattering_dynamical).parameters)
        kin_keys = set(inspect.signature(self.atomic_scattering_kinematic).parameters)
        kw_dyn = {k: v for k, v in kwargs.items() if k in dyn_keys}
        if any(k in F for k in ("fluorescence", "tds_analytic", "compton")):
            kw_dyn.setdefault("target_phase_step", 0.03)     # shared pass 1: -dphi^2/6 excitation bias
        cs = F.get("compton")
        if (isinstance(cs, dict) and str(cs.get("model", "atomistic")).lower() == "atomistic"
                and cs.get("incident_attenuation", True)):
            # incoherent losses of the beams in the shared pass 1 (elastic and layers alike)
            da = kw_dyn.get("diffuse_absorption", F.get("diffuse_absorption"))
            if da is None or da is False:
                kw_dyn["diffuse_absorption"] = {"elastic": False, "incoherent": True}
            elif isinstance(da, dict):
                kw_dyn["diffuse_absorption"] = dict(da, incoherent=True)
            elif isinstance(da, str):
                kw_dyn["diffuse_absorption"] = {"incoherent": True}
        kw_kin = {k: v for k, v in kwargs.items() if k in kin_keys}
        own = not isinstance(pass1_cache, dict)
        cache = pass1_cache if isinstance(pass1_cache, dict) else {}
        info = {}
        try:
            psi = None
            if not include_elastic:
                Ny_, Nz_ = detector.shape
                elastic = np.zeros((Nz_, Ny_))
            elif "thermal" in F:
                th = dict(F["thermal"])
                if kin:
                    seeds = th.get("seeds") or [int(sample.temp_params[3] or 0) + i
                                                for i in range(int(th.get("n_snapshots", 8)))]
                    tp = list(sample.temp_params)
                    acc = None
                    try:
                        for s in seeds:
                            sample.temp_params = [tp[0], tp[1], tp[2], s]
                            I = np.abs(self.atomic_scattering_kinematic(sample, detector, stage,
                                                                        **kw_kin)) ** 2
                            acc = I if acc is None else acc + I
                    finally:
                        sample.temp_params = tp
                    elastic = acc / len(seeds)
                else:
                    out = self.atomic_scattering_dynamical_thermal(sample, detector, stage, **th, **kw_dyn)
                    elastic = out["I_mean"]
                    info["thermal"] = {k: out[k] for k in ("I_coherent", "I_diffuse", "seeds", "msd_A2")}
            else:
                if kin:
                    psi = self.atomic_scattering_kinematic(sample, detector, stage, **kw_kin)
                else:
                    psi = self.atomic_scattering_dynamical(sample, detector, stage, pass1_cache=cache,
                                                           **kw_dyn)
                elastic = np.abs(psi).astype(np.float64) ** 2
            layers = {}
            if any(k in F for k in ("fluorescence", "tds_analytic", "compton")):
                kw1 = dict(kw_dyn)
                if kin:
                    kw1["M"] = 1
                if "env_store" not in cache:
                    self._pass1_context(sample, detector, stage, cache, "auto", kw1)
                if "fluorescence" in F:
                    fl = self.atomic_fluorescence(sample, detector, stage, pass1_cache=cache,
                                                  **F["fluorescence"])
                    info["fluorescence"] = fl.pop("info")
                    layers["fluorescence"] = sum(fl.values())
                    info["fluorescence_lines"] = fl
                if "tds_analytic" in F:
                    inf = {}
                    layers["tds_analytic"] = self.scattering_tds_analytic(
                        sample, detector, stage, pass1_cache=cache, info=inf, **F["tds_analytic"])
                    info["tds_analytic"] = inf
                if "compton" in F:
                    inf = {}
                    layers["compton"] = self.scattering_compton(
                        sample, detector, stage, pass1_cache=cache, info=inf, **F["compton"])
                    info["compton"] = inf
            total = elastic + sum(layers.values()) if layers else elastic.copy()
            return {"elastic": elastic, "psi": psi, "layers": layers, "total": total,
                    "features": dict(F), "info": info}
        finally:
            self._features = saved
            if own:
                self.release_pass1_cache(cache)

    def atomic_scattering_dynamical(self, sample, detector, stage,
                                    crystal=None,
                                    M=1,
                                    g_vectors=None,
                                    offset=None,
                                    use_gpu=True,
                                    n_slices=None,
                                    target_phase_step=0.1,
                                    kernel_radius=0,
                                    pad_factor=2,
                                    padding_mode="edge",
                                    absorption_multiplier=1.0,
                                    apply_polarization=False,
                                    remove_forward=True,
                                    spherical_decay=False,
                                    apply_propagation=True,
                                    analyser_mode="off",
                                    analyser_acceptance_angle_rad=25e-4,
                                    analyser_darwin_halfwidth_rad=0.0,
                                    NN_dist_A=None,
                                    convergent_regime_check="warn",
                                    commensurate_supercell=False,
                                    force_unconverged=False,
                                    dynamical_mode="forward_only",
                                    multi_gpu=False,
                                    n_gpus=None,
                                    periodic_transverse=False,
                                    obliquity_correction=True,
                                    walk_pixels_per_slice=1.0,
                                    spectral_taper=0.75,
                                    diagnostics=None,
                                    outgoing=None,
                                    diffuse_absorption=None,
                                    debye_waller_sigma2=None,
                                    pass1_cache=None,
                                    pass1_only=False,
                                    extend_beams=None,
                                    adaptive_beams=None):
        """
        Atomistic dynamical X-ray scattering via voxelized multi-beam
        multislice with per-atom Lippmann-Schwinger rescattering.

        Implements the master equation (Eq. 6 of the dynamical-method plan):
            psi(r_det) = psi_0(r_det) - (r_e * lambda^2 * k_0^2 / pi)
                         * sum_a F_a(Q) * G_0(r_det, r_a) * psi_dyn(r_a)
        where psi_dyn is recovered by trilinear sampling of the multislice
        envelope wavefields E_g_m at every atom position and recombining via
        the per-(atom, beam, pixel) phase
            Phi_{a,m,p} = 2*pi * g_m . r_a + k_0 |r_det - r_a| - k_in . r_a.

        Recovers vacuum kinematic (M=1, chi=0), refractive forward (M=1,
        amorphous), Beer-Lambert absorption (M=1, absorbing), two-beam
        Pendelloesung (M=2, perfect crystal at exact Bragg), Borrmann
        anomalous transmission (M=2, absorbing centrosymmetric crystal),
        and Takagi-Taupin defect imaging (M=2, defected crystal) as exact
        limits.

        Beam selection (M > 1) priority:
            1. Explicit ``g_vectors``: user-supplied reciprocal-lattice list.
            2. ``crystal`` object: nearest reflections to the Ewald sphere.
            3. Auto-detect: 3D FFT of atomic density (amorphous fallback to M=1).

        Args:
            sample: Chunked sample object.
            detector: Detector with ``pixel_coordinates`` (3, Ny*Nz) in Angstrom.
            stage: Stage providing ``rotation`` (3x3) and ``translation`` (3,).
            crystal: Optional crystal for fast beam selection.
            M (int): Number of coupled beams (1 = kinematic + transmission).
            g_vectors: Optional list of (3,) crystallographic-convention G
                vectors (1/Angstrom, no 2pi).
            offset: Optional complex field to subtract from the result.
            use_gpu (bool): Use GPU acceleration.
            n_slices (int or None): Number of depth slices; auto if None.
            target_phase_step (float): Per-slice phase step for auto-slicer.
            kernel_radius (int): Gaussian blur radius for chi maps.
            pad_factor (float): FFT padding factor for ASP propagation.
            padding_mode (str): "edge" or "constant".
            absorption_multiplier (float): Scale absorption (1.0 = physical).
            apply_polarization (bool): Apply per-pixel polarization factor.
            remove_forward (bool): Remove forward scattering at the kernel,
                with the per-pixel cone of each kernel; the forward window of
                set_forward_window belongs to the kinematic engine only.
            spherical_decay (bool): Apply 1/R decay.
            apply_propagation (bool): If True, apply per-beam ASP propagation
                step in the Lie-Trotter split-step (Eq. 11).  If False, the
                multislice is transmission-only, useful for column-approximation
                regimes (uniform crystal) and for backward compatibility.
            NN_dist_A (float or None): Nearest-neighbor distance in Angstrom,
                used by the convergent-regime check (master_plan I.6).
                If None and M > 1, estimated from a random subset of sample
                atoms; if estimation fails, the check is skipped with a
                warning.
            convergent_regime_check (str): One of {"off", "warn", "error"}.
                Controls behaviour when the existing beam grid pitch falls
                outside the convergent window [NN_dist/3, 1/(2*|g_max|)] for
                M > 1.  Default "warn".  Use "error" for validation pipelines
                that must not silently produce kinematic-only or biased
                output.
            commensurate_supercell (bool): If True, allow aggressive-mode
                voxel pitch (down to NN_dist/2) for perfect commensurate
                supercells.
            force_unconverged (bool): If True, suppress the RuntimeError
                that would otherwise be raised when |g_max|*NN_dist >= 1.5
                (collapsed window).  For diagnostic use only.
            dynamical_mode (str): One of {"forward_only", "full"}.
                "forward_only" (default) is the exact Lippmann-Schwinger
                form: the interior multi-beam field is sampled at every
                atom and summed with the free-space Green function, which
                already carries the exit-side dynamical effects (at the
                Bragg pixel the m>0 channel is the refraction/absorption
                integral of the diffracted wave, the m=0 channel its
                generation from the depleted forward wave).  "full" is a
                legacy distorted-wave variant kept for comparison; it
                additionally runs a reciprocal
                multislice via Lorentz reciprocity (master_plan II.7) to
                capture output-side dynamical corrections; the per-atom
                amplitude becomes the elementwise product of forward and
                reciprocal envelopes.  At symmetric Laue exact Bragg the
                two modes give the same answer at the Bragg peak (the
                output-side correction "absorbs" into the per-atom factor
                already present from the forward multislice exit value);
                differences are visible at off-Bragg detector pixels and
                in asymmetric geometries.
            multi_gpu (bool): If True, parallelise the Stage-4 LS kernel
                pass across all available CUDA devices.  Stages 1-3
                (chi_g build, multislice, atom-position envelope sampling)
                are replicated per the master_plan II.6a "default
                replicated" recommendation; only the LS pass is partitioned.
                Bit-identical to single-GPU within FP32 reduction-order noise.
                Default False.
            n_gpus (int or None): If multi_gpu=True, cap the number of GPUs
                used.  Default None = use all available.
            periodic_transverse (bool): Treat the beam grid as a periodic
                transverse supercell: chi deposition wraps, the propagator
                runs unpadded, atom sampling wraps.  With beam_size equal to
                the crystal's transverse extent this is the laterally
                infinite (plane-wave) crystal; a 1x1 grid is then the exact
                column approximation.  Default False.
            obliquity_correction (bool): Scale row m of the slice
                transmission by 1/cos(theta_m), theta_m the angle between
                beam m and the multislice axis (Takagi-Taupin path length
                per slice).  Default True; False reproduces the old
                equal-path form.
            walk_pixels_per_slice (float): With apply_propagation and
                n_slices=None, cap the slice thickness so a diffracted beam
                walks at most this many grid pitches per slice, and snap
                the slice count so the walk per slice is an integer number
                of pitches: the angular-spectrum step is then an exact
                translation and a hard-edged beam or crystal boundary is
                transported without band-limit ringing (a 4-pitch step
                leaves a staircase that rings at the grid scale).  Default 1.
            spectral_taper (float or None): With apply_propagation, apply a
                cos^2 low-pass to the envelope spectrum above this fraction
                of the grid Nyquist frequency after every propagation
                half-step.  Removes the grid-scale ringing a hard-edged beam
                or crystal boundary seeds in the split-step scheme; features
                resolved by >= ~4 pixels are unaffected.  None disables.
                Default 0.75.
            diagnostics (dict or None): If a dict is given it is filled in
                place with n_slices, edges_A, dz_A, beam_info, obliquity,
                dc_phase, depth_power (per-slice sum |E_m|^2),
                exit_envelopes (M arrays (NyB, NzB)) and, when the dict
                carries store_all=True on entry, envelopes (per-slice list
                of the M arrays); store_chi=True on entry also keeps
                chi_maps.  Default None.
            outgoing (dict or None): Outgoing distorted wave.  Each atom's
                emission is weighted by the exit factor t exp(i kappa d) of
                the averaged crystal along the pixel direction (refraction,
                absorption and surface transmission of the scattered wave on
                its way out), and channels within the forward band of the
                pixel direction are skipped.  With ``kossel`` (list of g'
                vectors, 1/A, lab), pixels outside the beams' forward bands
                also get the two-beam outgoing wave through g' (Kossel /
                Kikuchi lines of the diffuse scattering).  Keys and the
                far-field assumption: ``_outgoing_wave_tables``.  None (default)
                keeps the free-space emission.
            diffuse_absorption (None, float, "auto" or dict): Absorption of
                the coherent beams by the first-order diffuse scattering of
                the sub-grid disorder, added to Im chi_0 of every beam before
                the multislice (``_diffuse_absorption_maps``).  A float is a
                uniform mu in 1/A.  Default None.
            debye_waller_sigma2 (float or None): Mean-square displacement per
                component (A^2) of an averaged (thermal) crystal; every chi map
                (a, b) is scaled by exp(-2 pi^2 |g_a - g_b|^2 sigma2).  For
                pass 1 on static positions.  Default None.
            pass1_cache (dict or None): An empty dict is filled with the
                pass-1 state (envelope store, slicing, beams, chi_0 of the
                outgoing wave); a filled one skips the maps and the
                multislice, so frozen-phonon snapshots share one pass 1.
                Release the store with ``release_pass1_cache``.
            pass1_only (bool): Stop after pass 1 (fills ``pass1_cache``) and
                return None.
            extend_beams (dict or None): Candidate reflections (g vectors or
                crystals) whose kinematic amplitude over a column exceeds a
                threshold are added to the beam set (strongly scattering
                regions, e.g. twins); see ``_extend_beam_set``.  Default None.
            adaptive_beams (dict, True or None): Beam set from the atoms:
                lattice domains (no CIF), candidate channels on every beam's
                Ewald sphere screened by their first-order amplitude, closure
                loop over pass 1 (``_adaptive_dynamical``; settings
                ADAPTIVE_DEFAULTS).  M, crystal and extend_beams are ignored;
                g_vectors seed the set.  Default None.

        Pass 2 runs on mosaic_fast_multi (dispatch_multi) unless
        set_speedups(fast_pass2=False), the outgoing wave or the analyser is
        on, the distances are exact (distance_series off, or a detector too
        close for the |p - r| series at the phase tolerance, chosen as in the
        kinematic engine by _select_series_mode_once), or the series cannot
        meet the tolerance for a chunk; then on the general kernel
        (diagnostics['pass2']: kernel, "mixed" when only some chunks are
        declined; distance, series_terms).  Both kernels take the same
        per-pixel base phasor, so mixed chunks add coherently.

        Beam-grid pitch for M > 1: the chi_g maps are deposited with the
        analytic per-atom phase, so they are envelope quantities and the
        pitch should be coarse compared to the interatomic spacing (>= ~3
        NN distances; spiky, biased maps below that) and fine compared to
        the envelope features (beam edges, diffracted-beam walk-off
        thickness*tan(2 theta_B), strain fields).

        Returns:
            np.ndarray: Complex64 array of shape (Nz, Ny).
        """
        call_kw = {k: v for k, v in locals().items() if k not in ("self", "sample", "detector", "stage")}
        M = int(max(1, M))
        use_gpu = bool(use_gpu and (cp is not None))

        if not use_gpu:
            raise RuntimeError(
                "GPU is required for dynamical scattering (use_gpu=True, CuPy needed).")

        Ny, Nz = detector.shape
        final_result = np.zeros((Nz, Ny), dtype=np.complex64)

        chunk_total = int(sample.chunk_total or 0)
        if chunk_total == 0:
            if offset is not None:
                final_result -= offset
            return final_result

        # Constants (Angstrom units)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        two_pi = 2.0 * np.pi
        lam_A = float(self._wavelength) * 1e10
        kA = two_pi / lam_A   # 1/Angstrom
        # add-ons switched on with set_features, for arguments left at None
        F = self.get_features()
        if outgoing is None and ("outgoing" in F or "kossel" in F):
            outgoing = dict(F.get("outgoing") or {})
            if "kossel" in F:
                outgoing.setdefault("kossel", F["kossel"])
        if diffuse_absorption is None:
            diffuse_absorption = F.get("diffuse_absorption")
        if debye_waller_sigma2 is None:
            debye_waller_sigma2 = F.get("debye_waller_sigma2")
        if extend_beams is None:
            extend_beams = F.get("extend_beams")
        if adaptive_beams is None:
            adaptive_beams = F.get("adaptive_beams")
        if (adaptive_beams is not None and adaptive_beams is not False
                and not (isinstance(pass1_cache, dict) and "env_store" in pass1_cache)):
            return self._adaptive_dynamical(sample, detector, stage, adaptive_beams, call_kw)
        abs_m = float(absorption_multiplier)

        # ---------------- 1. Depth bounds ----------------------------------
        cache_hit = isinstance(pass1_cache, dict) and ("env_store" in pass1_cache)
        if cache_hit:
            s_min_A, s_max_A = pass1_cache["depth_bounds"]
        else:
            s_min_A, s_max_A = self._compute_global_depth_bounds(sample, stage)
        thickness_A = float(max(0.0, s_max_A - s_min_A))
        periodic = bool(periodic_transverse)
        diag = diagnostics if isinstance(diagnostics, dict) else None

        # ---------------- 2. Beam selection (with cos_theta) ----------------
        k_hat = np.asarray(self._direction, dtype=np.float64)
        k_hat = k_hat / np.linalg.norm(k_hat)
        k0_vec = (kA * k_hat).astype(np.float64)

        if M > 1:
            if g_vectors is not None:
                beam_info = self._beams_from_g_vectors(g_vectors, k0_vec, kA)
            elif crystal is not None:
                beam_info = self._auto_select_beams(crystal, stage, M_max=M)
            else:
                beam_info = self._auto_detect_beams(sample, stage, M_max=M)
            M = len(beam_info)
        else:
            beam_info = [{
                "hkl": (0, 0, 0),
                "G": np.zeros(3, dtype=np.float32),
                "k_vec": k0_vec.astype(np.float64),
                "excitation_error": 0.0,
                "cos_theta": 1.0,
            }]
        if cache_hit:
            beam_info = pass1_cache["beam_info"]
        elif extend_beams:
            beam_info, ext_info = self._extend_beam_set(
                sample, stage, beam_info, s_min_A, s_max_A, periodic, kernel_radius,
                extend_beams)
            if diag is not None:
                diag["extend_beams"] = ext_info
        beam_info = self._consistent_carriers(beam_info)
        M = len(beam_info)

        # Per-beam geometry along the multislice axis (= beam axis k_hat):
        #   obliquity  1/cos(theta_m)      Takagi-Taupin path per slice
        #   dc_rate    sqrt(k^2-|k_m,perp|^2) - k_m,axis   [rad/A]
        # dc_rate is the k_t = 0 propagator phase, i.e. the excitation
        # error of beam m; it is applied as a scalar per slice when the
        # propagation step is off (column approximation) and is contained
        # in the angular-spectrum step otherwise.
        e1_v = np.asarray(self._beam_e1, dtype=np.float64)
        e2_v = np.asarray(self._beam_e2, dtype=np.float64)

        def _beam_geometry(binfo):
            obl, rate, tan_walk, pitch_walk = [], [], [], []
            for bd in binfo:
                kv = np.asarray(bd["k_vec"], dtype=np.float64)
                k_ax = float(np.dot(kv, k_hat))
                kp1 = float(np.dot(kv, e1_v))
                kp2 = float(np.dot(kv, e2_v))
                ct = k_ax / kA if kA > 0 else 1.0
                if obliquity_correction and ct > 0.05:
                    obl.append(1.0 / ct)
                else:
                    obl.append(1.0)
                kt2 = kp1 * kp1 + kp2 * kp2
                rate.append(float(np.sqrt(max(kA * kA - kt2, 0.0)) - k_ax))
                # walk-off resolution: only axes with more than one cell
                # matter (a single periodic cell is invariant along its axis)
                kw1 = kp1 if NyB > 1 else 0.0
                kw2 = kp2 if NzB > 1 else 0.0
                kt = float(np.hypot(kw1, kw2))
                if kt > 1e-12 and k_ax > 1e-12:
                    tan_walk.append(kt / k_ax)
                    pitch_walk.append(float(np.hypot(kw1 * self._beam_du,
                                                     kw2 * self._beam_dv)) / kt)
                else:
                    tan_walk.append(0.0)
                    pitch_walk.append(float(min(self._beam_du, self._beam_dv)))
            return obl, rate, tan_walk, pitch_walk

        obliquity, dc_rate, tan_walk, pitch_walk = _beam_geometry(beam_info)

        # ---------------- 2.5 Beam-grid pitch check (M > 1) -----------------
        # The chi_g maps are envelope quantities (analytic per-atom phase),
        # so the pitch must be COARSE relative to the interatomic spacing:
        # below ~3 NN distances a voxel column holds 0 or 1 atom row, the
        # maps turn spiky and the sampled per-atom amplitudes are biased.
        # On the coarse side the pitch only has to resolve the envelope
        # (walk-off, beam edges, strain fields); advisory only.
        if M > 1 and convergent_regime_check != "off":
            check_mode = str(convergent_regime_check).lower().strip()
            if check_mode not in ("off", "warn", "error"):
                check_mode = "warn"
            NN_resolved = NN_dist_A
            if NN_resolved is None:
                NN_resolved = self._estimate_nearest_neighbor_distance(
                    sample, n_samples=2048)
            msgs = []
            du_now = float(self._beam_du)
            dv_now = float(self._beam_dv)
            if NN_resolved is not None and NN_resolved > 0:
                lo = 3.0 * float(NN_resolved)
                if du_now < lo and not (periodic and NyB == 1):
                    msgs.append(f"du={du_now:.3f} A < 3*NN={lo:.3f} A (too fine: "
                                f"spiky chi maps, biased per-atom amplitudes)")
                if dv_now < lo and not (periodic and NzB == 1):
                    msgs.append(f"dv={dv_now:.3f} A < 3*NN={lo:.3f} A (too fine: "
                                f"spiky chi maps, biased per-atom amplitudes)")
            else:
                msgs.append("NN_dist_A could not be resolved; pitch check "
                            "skipped (pass NN_dist_A explicitly)")
            if apply_propagation and not (periodic and NyB * NzB == 1):
                walk = max((t * thickness_A for t in tan_walk), default=0.0)
                if walk > 0.0 and max(du_now, dv_now) > 0.25 * walk:
                    msgs.append(f"pitch {max(du_now, dv_now):.1f} A is coarse "
                                f"against the diffracted-beam walk-off "
                                f"{walk:.1f} A over the thickness; the "
                                f"envelope may be under-resolved")
            if msgs:
                msg = ("[atomic_scattering_dynamical] beam-grid pitch: "
                       + "; ".join(msgs))
                if check_mode == "error" and any("too fine" in m for m in msgs):
                    raise RuntimeError(msg)
                warnings.warn(msg)

        # ---------------- 1b. Slicing --------------------------------------
        # M = 1 uses the legacy column-integral chi_0, except on a periodic
        # cell: that deposition neither wraps nor keeps the atoms of a 1 x 1
        # grid (0 <= iu <= NyB - 1), so the periodic case takes the wrapped
        # voxel-density maps of the M > 1 path.
        legacy_m1 = (M == 1) and not periodic
        delta_list_cached = None
        beta_list_cached = None
        if cache_hit:
            n_final = int(pass1_cache["n_final"])
            edges_A = pass1_cache["edges_A"]
        elif thickness_A <= 0.0:
            n_final = 1
            edges_A = np.array([0.0, 1.0], dtype=np.float32)
        elif n_slices is not None:
            n_final = int(max(1, n_slices))
            edges_A = np.linspace(s_min_A, s_max_A, n_final + 1, dtype=np.float32)
        elif legacy_m1:
            (n_final, edges_A,
             delta_list_cached, beta_list_cached, _) = \
                self._auto_slice_count_linear_regime(
                    sample=sample, stage=stage,
                    kernel_radius=kernel_radius,
                    target_step=float(target_phase_step),
                    use_gpu=use_gpu, max_slices=2048,
                    n_init=None, absorption_multiplier=abs_m,
                )
        else:
            # Coupling-resolved slice count.  A one-slice probe of the chi_g
            # maps gives max |chi_g|; every per-slice phase must stay below
            # target_phase_step:
            #   coupling / refraction   (pi/lambda) dz |chi| ob_max
            #   excitation error        |dc_rate| dz
            #   walk-off (propagation)  dz tan(theta_m) <= walk_pixels * pitch
            ts = float(max(1e-6, target_phase_step))
            edges_probe = np.array([s_min_A, s_max_A], dtype=np.float32)
            sf_probe = self._build_structure_factor_maps_gpu(
                sample, stage, edges_probe, beam_info, kernel_radius,
                born_convention=True, periodic=periodic)
            chi_max = 0.0
            for key in sf_probe:
                chi_max = max(chi_max, float(np.max(np.abs(sf_probe[key][0]))))
            del sf_probe
            n_coup = int(np.ceil(np.pi / lam_A * thickness_A * chi_max
                                 * max(obliquity) / ts))
            n_dc = int(np.ceil(max(abs(r) for r in dc_rate) * thickness_A / ts))
            n_walk = 0
            if apply_propagation and not (periodic and NyB * NzB == 1):
                wp = float(max(0.5, walk_pixels_per_slice))
                for t_w, p_w in zip(tan_walk, pitch_walk):
                    if t_w > 0.0 and p_w > 0.0:
                        n_walk = max(n_walk, int(np.ceil(
                            thickness_A * t_w / (wp * p_w))))
            n_final = int(min(max(4, n_coup, n_dc, n_walk), 2048))
            # Snap to an integer-pitch walk per slice for the dominant
            # walking beam (exact translation in the propagation step).
            if apply_propagation and not (periodic and NyB * NzB == 1):
                walks = [(t_w * thickness_A, p_w) for t_w, p_w in zip(tan_walk, pitch_walk)
                         if t_w > 0.0 and p_w > 0.0]
                if walks:
                    w_tot, p_w = max(walks, key=lambda w: w[0] / w[1])
                    m_pix = max(1, int(np.floor(w_tot / (p_w * n_final))))
                    n_snap = int(round(w_tot / (m_pix * p_w)))
                    if 1 <= n_snap <= 2048:
                        n_final = max(n_final if m_pix > 1 else 1, n_snap)
            edges_A = np.linspace(s_min_A, s_max_A, n_final + 1, dtype=np.float32)
            self._log("verbose",
                      f"[beam] dynamical slicing: n={n_final} "
                      f"(coupling {n_coup}, excitation {n_dc}, walk {n_walk}; "
                      f"max|chi_g|={chi_max:.3e})")

        dz_A = float(thickness_A) / max(n_final, 1)
        dc_phase = [r * dz_A for r in dc_rate]

        # ---------------- 3. Build chi maps --------------------------------
        # M=1 (not periodic): legacy column-integral chi_0 from _compute_beam_slice_integrals_*.
        #      Transmission step uses k_A = kA = 2*pi/lambda (no dz; dz is
        #      absorbed into the column-integral chi).  Legacy convention,
        #      used by the M=1 path (atomic_transmission and friends).
        # M>1: voxel-density Born-convention chi_g maps.  Per Eq. 10 of the
        #      dynamical-method plan, the transmission propagator is
        #      exp(-i * pi * dz / lambda * X), so the transmission-step
        #      phase prefactor is k_A = pi / lambda * dz_A, not
        #      2*pi/lambda * dz_A: the (1/pi) in the chi prefactor (Eq. 7)
        #      pairs with the (pi) in the transmission propagator, and 2*pi
        #      doubles the Pendellosung frequency.
        if cache_hit:
            chi_maps = None
            transmission_k_A = float(pass1_cache["transmission_k_A"])
        elif legacy_m1:
            transmission_k_A = float(kA)
            if thickness_A > 0.0:
                if delta_list_cached is None or beta_list_cached is None:
                    delta_list, beta_list = self._compute_beam_slice_integrals_gpu(
                        sample, stage, edges_A, kernel_radius)
                else:
                    delta_list = delta_list_cached
                    beta_list = beta_list_cached
                chi_maps = {(0, 0): []}
                for k in range(n_final):
                    dk = delta_list[k] if isinstance(delta_list[k], np.ndarray) \
                        else delta_list[k].get()
                    bk = beta_list[k] if isinstance(beta_list[k], np.ndarray) \
                        else beta_list[k].get()
                    chi_k = np.empty((NyB, NzB), dtype=np.complex64)
                    chi_k.real = -dk.astype(np.float32)
                    chi_k.imag = np.maximum((abs_m * bk).astype(np.float32), 0.0)
                    chi_maps[(0, 0)].append(chi_k)
            else:
                chi_maps = {(0, 0): [np.zeros((NyB, NzB), dtype=np.complex64)
                                     for _ in range(n_final)]}
        else:
            # Eq. 10:  E(z+dz) = exp(-i * pi * dz / lambda * X) E(z)
            # so the kernel prefactor (kernel multiplies M = i * k_dz * X)
            # must equal (pi / lambda) * dz, not (2*pi / lambda) * dz.
            transmission_k_A = float(np.pi / lam_A) * float(dz_A)
            if thickness_A > 0.0:
                sf_maps = self._build_structure_factor_maps_gpu(
                    sample, stage, edges_A, beam_info, kernel_radius,
                    born_convention=True, periodic=periodic)
                chi_maps = {}
                for key in sf_maps:
                    chi_maps[key] = []
                    for k in range(n_final):
                        chi_k = -sf_maps[key][k].astype(np.complex64)
                        chi_k.imag *= abs_m
                        chi_maps[key].append(chi_k)
            else:
                chi_maps = {}
                for a in range(M):
                    for b in range(M):
                        chi_maps[(a, b)] = [np.zeros((NyB, NzB), dtype=np.complex64)
                                            for _ in range(n_final)]

        # ---------------- 3b. Averaged-crystal corrections -----------------
        # Static Debye-Waller factor of an averaged (thermal) crystal, and the
        # absorption of every beam by its own first-order diffuse scattering
        # (Im chi_0 += mu / k; the M = 1 column maps hold chi_0 dz / 2).
        da_info = None
        if not cache_hit and thickness_A > 0.0:
            if debye_waller_sigma2 is not None and M > 1:
                s2 = float(debye_waller_sigma2)
                for (a, b) in list(chi_maps.keys()):
                    dg = (np.asarray(beam_info[a]["G"], np.float64)
                          - np.asarray(beam_info[b]["G"], np.float64))
                    fac = np.float32(np.exp(-2.0 * np.pi ** 2 * float(dg @ dg) * s2))
                    if fac != 1.0:
                        chi_maps[(a, b)] = [m * fac for m in chi_maps[(a, b)]]
            if diffuse_absorption is not None and diffuse_absorption is not False:
                mu_maps, da_info = self._diffuse_absorption_maps(
                    sample, stage, edges_A, beam_info, periodic, diffuse_absorption,
                    polarization=bool(apply_polarization))
                dz_sl = np.diff(np.asarray(edges_A, dtype=np.float64))
                for key in chi_maps:
                    if key[0] != key[1]:
                        continue
                    for k_sl in range(n_final):
                        add = mu_maps[k_sl] * ((dz_sl[k_sl] / (2.0 * kA)) if legacy_m1 else (1.0 / kA))
                        chi_maps[key][k_sl] = (chi_maps[key][k_sl] + 1j * add).astype(np.complex64)
                if diag is not None:
                    diag["diffuse_absorption"] = da_info
                self._log("verbose",
                          f"[beam] diffuse absorption: mean mu = {da_info['mu_mean_perA'] * 1e8:.2f} 1/cm")

        if diag is not None:
            diag.update({
                "n_slices": int(n_final),
                "edges_A": np.asarray(edges_A, dtype=np.float64),
                "dz_A": float(dz_A),
                "thickness_A": float(thickness_A),
                "beam_info": beam_info,
                "obliquity": list(obliquity),
                "dc_phase": list(dc_phase),
                "transmission_k_A": float(transmission_k_A),
                "periodic": periodic,
            })
            if diag.get("store_chi", False):
                diag["chi_maps"] = chi_maps

        # ---------------- 4/5. Pass 1: multislice -> envelope store ---------
        # The slice fields are stored at every slice boundary (slices x grid,
        # independent of the atom count); the atoms are streamed against them
        # in pass 2 below.  No per-atom state for the whole sample is held.
        keep_store = isinstance(pass1_cache, dict)
        if cache_hit:
            env_store, env_path = pass1_cache["env_store"], None
            da_info = pass1_cache.get("da_info")
        else:
            env_store, env_path = self._run_multislice_store(
                chi_maps, beam_info, transmission_k_A, dz_A, n_final,
                NyB, NzB, M, thickness_A,
                apply_propagation=apply_propagation,
                slice_iter_reverse=False,
                initial_envelope=None,
                obliquity=obliquity,
                periodic=periodic,
                dc_phase=dc_phase,
                record=diag,
                spectral_taper=spectral_taper,
            )
            if keep_store:
                pass1_cache.update({
                    "env_store": env_store, "env_path": env_path,
                    "depth_bounds": (float(s_min_A), float(s_max_A)),
                    "beam_info": beam_info, "n_final": int(n_final),
                    "edges_A": edges_A, "transmission_k_A": float(transmission_k_A),
                    "da_info": da_info, "periodic": periodic,
                    "kernel_radius": kernel_radius})
                env_path = None
        if pass1_only:
            return None
        env_store_R, env_path_R = None, None

        # ---------------- 5b. Reciprocal multislice (dynamical_mode="full") -
        # Legacy distorted-wave variant (master_plan II.7).  The default
        # forward_only path is already the exact Lippmann-Schwinger form
        # (interior field sampled at every atom, free-space Green function to
        # the detector), so this product form double counts the exit-side
        # coupling; it is kept for comparison only.
        dyn_mode_str = str(dynamical_mode or "forward_only").lower().strip()
        if dyn_mode_str not in ("forward_only", "full"):
            warnings.warn(
                f"[atomic_scattering_dynamical] unknown dynamical_mode="
                f"{dynamical_mode!r}; defaulting to 'forward_only'.")
            dyn_mode_str = "forward_only"
        if dyn_mode_str == "full" and cache_hit:
            raise ValueError("dynamical_mode='full' needs the chi maps; not with a filled pass1_cache")
        if dyn_mode_str == "full" and M > 1 and thickness_A > 0.0 and dz_A > 0.0:
            warnings.warn(
                "[atomic_scattering_dynamical] dynamical_mode='full' is a "
                "legacy distorted-wave product form; 'forward_only' is the "
                "exact Lippmann-Schwinger path.")
            mp_h = np.asarray(detector.pixel_coordinates)
            cidx_pix = (Nz // 2) * Ny + (Ny // 2)
            cx_A = float(mp_h[0, cidx_pix])
            cy_A = float(mp_h[1, cidx_pix])
            cz_A = float(mp_h[2, cidx_pix])
            cnorm_A = float(np.sqrt(cx_A * cx_A + cy_A * cy_A + cz_A * cz_A))
            if cnorm_A > 0:
                k_out_central = (kA / cnorm_A) * np.array(
                    [cx_A, cy_A, cz_A], dtype=np.float64)
            else:
                k_out_central = beam_info[0]["k_vec"].astype(np.float64) + \
                                np.asarray(beam_info[1]["G"], dtype=np.float64)

            beam_info_recip = []
            for m_idx in range(M):
                G_m = np.asarray(beam_info[m_idx]["G"], dtype=np.float64)
                k_recip_m = -k_out_central + G_m
                cos_theta_recip = float(abs(k_recip_m[2]) / kA) if kA > 0 else 1.0
                beam_info_recip.append({
                    "hkl": beam_info[m_idx].get("hkl", (0, 0, 0)),
                    "G": G_m.astype(np.float32),
                    "k_vec": k_recip_m.astype(np.float64),
                    "excitation_error": 0.0,
                    "cos_theta": cos_theta_recip,
                })
            obliquity_r, dc_rate_r, _, _ = _beam_geometry(beam_info_recip)

            initial_env_recip = [cp.ones((NyB, NzB), dtype=cp.complex64)]
            for _m in range(1, M):
                initial_env_recip.append(cp.zeros((NyB, NzB), dtype=cp.complex64))
            env_store_R, env_path_R = self._run_multislice_store(
                chi_maps, beam_info_recip, transmission_k_A, dz_A, n_final,
                NyB, NzB, M, thickness_A,
                apply_propagation=apply_propagation,
                slice_iter_reverse=True,
                initial_envelope=initial_env_recip,
                obliquity=obliquity_r,
                periodic=periodic,
                dc_phase=[r * dz_A for r in dc_rate_r],
                record=None,
                spectral_taper=spectral_taper,
            )
            del initial_env_recip
            cp.get_default_memory_pool().free_all_blocks()

        chunk_ids = list(range(1, int(sample.chunk_total or 0) + 1))

        # ---------------- 6. LS kernel set-up (constant across chunks) -----

        db_f0 = self.parse_f0_db_all('f0_WaasKirf.dat')
        db_f1f2 = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')

        # Per-element f0(0) and anomalous (f1, f2), computed once.  Indexed
        # by element symbol, not by atom, so these stay small.
        f0_zero_lookup = {}
        anom_lookup = {}
        for el_sym, f0p in db_f0.items():
            f0_zero_lookup[el_sym] = float(
                f0p[5] + f0p[0] + f0p[1] + f0p[2] + f0p[3] + f0p[4]
            )
        # f0 + f' - i f'' (anomalous_term), the sign of the chi_g deposition
        # and of the kinematic kernels.
        for el_sym, tbl in db_f1f2.items():
            anom_lookup[el_sym] = self.anomalous_term(self._energy, tbl)

        # Build kernel with this specific M (cached by build_interaction_kernel)
        if not hasattr(self, "_phase_tol_rad"):
            self._phase_tol_rad = 1e-3
        # |p - r| as a series where it meets the phase tolerance at the
        # closest pixel, else exact, as in the kinematic engine.
        dist_mode = self._select_series_mode_once(sample, detector, safety_t_thresh=0.5, verbose=True)

        use_ow = outgoing is not None and outgoing is not False

        # Outgoing-wave launch tables (constant across chunks), one copy per
        # device.
        ow_tab = None
        ow_dev = {}
        if use_ow:
            ow_spec = dict(outgoing) if isinstance(outgoing, dict) else {}
            if da_info is not None and "chi0" not in ow_spec:
                ow_spec["chi0_add"] = 1j * float(da_info["mu_mean_perA"]) / kA
            if cache_hit and "ow_chi0" in pass1_cache and "chi0" not in ow_spec:
                ow_spec["chi0"] = pass1_cache["ow_chi0"]
            ow_tab = self._outgoing_wave_tables(
                sample, stage, detector, beam_info, periodic, s_min_A, s_max_A,
                kernel_radius, ow_spec, chi_cache=(pass1_cache if keep_store else None))
            if keep_store:
                pass1_cache["ow_chi0"] = ow_tab["info"]["chi0"]
            if diag is not None:
                diag["outgoing"] = ow_tab["info"]
            self._log("verbose",
                      f"[beam] outgoing wave: chi0={ow_tab['info']['chi0']:.4e}, "
                      f"{ow_tab['nf']} face pair(s), forward band "
                      f"{ow_tab['info']['forward_band_perA']:.4f} 1/A, "
                      f"{ow_tab['info']['n_branch']} Kossel pixels")
        lat_pre = bool(getattr(self, "_fast_prepass", True))
        ow_kw = dict(out_wave=use_ow,
                     ow_nf=(ow_tab["nf"] if use_ow else 1),
                     ow_kossel=bool(use_ow and ow_tab["info"]["n_branch"] > 0),
                     lattice_pre=lat_pre, pixel_phasor=True)
        interaction_kernel = self.build_interaction_kernel(
            series_terms=self._series_terms,
            force_mode=("series" if self._global_use_series else "exact"),
            m_beams=M,
            **ow_kw,
        )

        def _ow_args():
            if ow_tab is None:
                return ()
            dev = int(cp.cuda.runtime.getDevice())
            if dev not in ow_dev:
                ow_dev[dev] = (
                    np.int32(ow_tab["nf"]),
                    cp.asarray(ow_tab["face"].ravel()),
                    cp.asarray(ow_tab["pixf"].ravel()),
                    np.float32(ow_tab["qfw2"]),
                    cp.asarray(ow_tab["pixb"].ravel()),
                )
            return ow_dev[dev]

        # Base phasor of the general kernel, the fast kernel's pixel_phasor:
        # chunks the fast kernel declines then add coherently.
        phz_dev = {}

        def _phasor(xg_, yg_, zg_):
            dev = int(cp.cuda.runtime.getDevice())
            if dev not in phz_dev:
                phz_dev[dev] = pixel_phasor(xg_, yg_, zg_, k_in_x)
            return phz_dev[dev]

        # Pack g vectors (1/Angstrom) -> 1/m for the kernel.  Tiny GPU array,
        # constant across all atoms, allocated once for the whole pass.
        g_vecs_host = np.zeros((M, 3), dtype=np.float32)
        for m_idx in range(M):
            g_vecs_host[m_idx, :] = (
                np.asarray(beam_info[m_idx]["G"], dtype=np.float32) * 1e10
            )
        g_vecs_d = cp.asarray(g_vecs_host.ravel())

        # Forward beam wavevector (1/m) used by the kernel for the global
        # phase reference (sincos_k_times_reduced).  The lattice-vector
        # phase factors for m > 0 enter the M-channel sum (Eq. 13) with the
        # amplitudes when lattice_prepass is on (_lattice_prepass), else
        # inside the kernel.
        k_vec_A0 = beam_info[0]["k_vec"]
        k_in_x = np.float32(float(k_vec_A0[0]) * 1e10)
        k_in_y = np.float32(float(k_vec_A0[1]) * 1e10)
        k_in_z = np.float32(float(k_vec_A0[2]) * 1e10)

        # Detector coordinates (meters) -- constant across chunks.
        mp = detector.pixel_coordinates
        xg = cp.asarray((mp[0, :].astype(np.float32) / 1e10))
        yg = cp.asarray((mp[1, :].astype(np.float32) / 1e10))
        zg = cp.asarray((mp[2, :].astype(np.float32) / 1e10))

        dfield_gpu = cp.zeros((Ny * Nz,), dtype=cp.complex64)
        block2d = (16, 16)
        grid2d = ((Ny + block2d[0] - 1) // block2d[0],
                  (Nz + block2d[1] - 1) // block2d[1])

        remove_forward_flag = np.int32(1 if remove_forward else 0)
        apply_polarization_flag = np.int32(1 if apply_polarization else 0)
        apply_decay_flag = np.int32(1 if spherical_decay else 0)
        pol_rate = np.float32(getattr(self, "_pol_perp_rate", 0.5))

        # Resolve analyser arguments (mirror atomic_direct_interaction's
        # convention).  ``analyser_mode``: "off" (default), "top-hat" /
        # "tophat" / "top_hat", or "darwin" / "rolloff".  When enabled, the
        # analyser centre direction is the unit vector from sample origin
        # to the geometric centre of the detector pixel array.
        if isinstance(analyser_mode, str):
            _am = analyser_mode.strip().lower()
            if _am in ("off", "none", "disabled"):
                analyser_kind_int = 0
            elif _am in ("top_hat", "tophat", "top-hat", "top"):
                analyser_kind_int = 1
            elif _am in ("darwin", "rolloff", "roll-off"):
                analyser_kind_int = 2
            else:
                analyser_kind_int = 0
        else:
            analyser_kind_int = int(analyser_mode)
            if analyser_kind_int not in (0, 1, 2):
                analyser_kind_int = 0
        apply_analyser_flag = np.int32(1 if analyser_kind_int != 0 else 0)
        analyser_kind_flag = np.int32(analyser_kind_int)

        # Centre direction for the analyser = unit vector from origin to the
        # geometric centre pixel of the detector.
        if apply_analyser_flag:
            mp_h = np.asarray(detector.pixel_coordinates)
            cidx = (Nz // 2) * Ny + (Ny // 2)
            cx_m = float(mp_h[0, cidx]) / 1e10
            cy_m = float(mp_h[1, cidx]) / 1e10
            cz_m = float(mp_h[2, cidx]) / 1e10
            cnorm = float(np.sqrt(cx_m * cx_m + cy_m * cy_m + cz_m * cz_m))
            if cnorm > 0:
                cx_m /= cnorm
                cy_m /= cnorm
                cz_m /= cnorm
        else:
            cx_m = cy_m = cz_m = 0.0
        centre_x_f = np.float32(cx_m)
        centre_y_f = np.float32(cy_m)
        centre_z_f = np.float32(cz_m)
        accept_angle_f = np.float32(float(analyser_acceptance_angle_rad))
        darwin_hw_f = np.float32(float(analyser_darwin_halfwidth_rad))

        # Scatter sub-chunk sized to 90 % of the free GPU memory at call
        # time.  Per sub-chunk:
        #   amp slice: nA * M * 8 bytes (complex64)
        #   pos / k / form-factor slices: ~50 bytes / atom (already on GPU)
        # GPU peak per call ~ nA * (50 + 8*M) bytes.  nA capped at 50M to
        # bound kernel runtime.
        try:
            free_gpu_b, _ = cp.cuda.runtime.memGetInfo()
            bytes_per_atom = 50 + 8 * M
            SCATTER_CHUNK = int(min(
                50_000_000,
                max(500_000, (0.9 * free_gpu_b) // max(bytes_per_atom, 1))
            ))
        except Exception:
            SCATTER_CHUNK = 500_000

        # The kernel indexes chunk_org[base / CHUNK_SIZE] with ``base`` local
        # to each launch, so every scatter sub-chunk must start on a
        # CHUNK_SIZE boundary; otherwise the launch reads a neighbouring
        # chunk origin.  That misreads rather than crashes, so the alignment
        # is enforced here.
        _kernel_chunk = int(getattr(self, "_kernel_chunk_size", 128))
        SCATTER_CHUNK = max(_kernel_chunk,
                            (SCATTER_CHUNK // _kernel_chunk) * _kernel_chunk)

        # Smallest sample-to-pixel distance, used by the origin policy.
        _R0_min = float(cp.sqrt(xg * xg + yg * yg + zg * zg).min())

        # Pass 2 on mosaic_fast_multi where it applies (set_speedups fast_pass2);
        # a chunk it declines runs on the general kernel (same base phasor,
        # _phasor).
        fast_p2, fast_why = self._fast_pass2_applicable(use_ow, analyser_kind_int)
        G_beams = np.array([np.asarray(bd["G"], dtype=np.float64) for bd in beam_info]).reshape(M, 3)
        fast_info = {}
        fast_dirs = None
        if fast_p2:
            _mp = np.asarray(mp, dtype=np.float64)
            _ix = np.unique(np.linspace(0, _mp.shape[1] - 1, min(_mp.shape[1], 2048)).astype(np.int64))
            fast_dirs = (_mp[:, _ix] / np.maximum(np.linalg.norm(_mp[:, _ix], axis=0), 1e-300)).T
        self._log("verbose", "[beam] dynamical pass 2: " + ("fast multi-beam kernel" if fast_p2
                                                           else f"general kernel ({fast_why})"))

        # ---------------- 7. Pass 2: stream chunks -> sample -> LS kernel --
        # Per chunk: rebuild the FP32-robust atom table from disk, gather the
        # stored slice fields at the atom depths, launch the LS kernel, free.
        # Host and GPU memory are bounded by one chunk plus the envelope
        # store, so the atom count only sets the runtime, as in the kinematic
        # kernel.
        store_atom_amps = bool(diag is not None and diag.get("store_atom_amps", False))
        if store_atom_amps:
            diag["atom_M_amps_per_chunk"] = {}
            diag["per_chunk_tables"] = {"_meta": {"N_total_all": 0, "chunk_ids": []}}
        progress = {"chunks": 0, "atoms": 0}
        progress_lock = threading.Lock()

        def _chunk_amplitudes(cid):
            tbls = self._build_atom_table_for_multislice(
                sample, stage, edges_A, n_final, only_chunks=[cid])
            if tbls is None:
                return None
            tbl = tbls[cid]
            amps_g = self._sample_envelopes_from_store(
                env_store, tbl, n_final, NyB, NzB, M,
                periodic=periodic, reverse=False)
            if env_store_R is not None:
                amps_g *= self._sample_envelopes_from_store(
                    env_store_R, tbl, n_final, NyB, NzB, M,
                    periodic=periodic, reverse=True)
            if store_atom_amps:
                with progress_lock:
                    diag["atom_M_amps_per_chunk"][cid] = cp.asnumpy(amps_g)
                    diag["per_chunk_tables"][cid] = tbl
                    diag["per_chunk_tables"]["_meta"]["chunk_ids"].append(cid)
                    diag["per_chunk_tables"]["_meta"]["N_total_all"] += int(tbl["N_total"])
            return tbl, amps_g

        def _ls_chunk(cid, kern, xg_, yg_, zg_, dfield_, g_vecs_):
            got = _chunk_amplitudes(cid)
            if got is None:
                return
            tbl, amps_g = got
            N_chunk = int(tbl["N_total"])
            if N_chunk == 0:
                return
            if fast_p2 and self._fast_pass2_chunk(
                    tbl, amps_g, G_beams, k_in_x, xg_, yg_, zg_, dfield_, Ny, Nz, remove_forward,
                    apply_polarization, spherical_decay, _R0_min, (db_f0, f0_zero_lookup, anom_lookup),
                    dirs=fast_dirs, info=fast_info):
                del amps_g, tbl
                cp.get_default_memory_pool().free_all_blocks()
                with progress_lock:
                    progress["chunks"] += 1
                    progress["atoms"] += N_chunk
                    progress["fast"] = progress.get("fast", 0) + 1
                return
            if lat_pre and np.any(G_beams != 0.0):
                amps_g = self._lattice_prepass(tbl["all_pos"], amps_g, G_beams)
            # ---- per-chunk local origins ------------------------------
            # Positions are Morton-sorted so that each CHUNK_SIZE block is
            # spatially compact, then passed to the kernel as offsets from
            # that block's own origin.  The FP32 phase floor then scales as
            # k * |offset| * eps rather than k * |r_atom| * eps.
            pos_m_g = cp.asarray((tbl["all_pos"] / 1e10).astype(np.float32))
            use_origins, eps_geom = self._origin_policy(pos_m_g, _R0_min)
            order_g = self._morton_order_gpu(pos_m_g) if use_origins else None
            if order_g is not None:
                pos_m_g = pos_m_g[order_g]
                amps_g = amps_g[order_g]
            order_np = None if order_g is None else cp.asnumpy(order_g)
            if use_origins:
                off_g, org_d = self._chunk_origins_gpu(pos_m_g, _kernel_chunk)
            else:
                off_g, org_d = pos_m_g, cp.zeros((3,), dtype=cp.float32)
            px_chunk = cp.ascontiguousarray(off_g[:, 0])
            py_chunk = cp.ascontiguousarray(off_g[:, 1])
            pz_chunk = cp.ascontiguousarray(off_g[:, 2])
            del off_g, pos_m_g
            if order_g is not None:
                del order_g
            apply_origin_flag = np.int32(1 if use_origins else 0)
            self._log(
                "verbose",
                f"[beam] LS chunk {cid}: {N_chunk} atoms, local origins "
                f"{'on' if use_origins else 'off'} "
                f"(eps_geom={eps_geom:.3e}, CHUNK={_kernel_chunk}, "
                f"sorted={'no' if order_np is None else 'yes'})"
            )

            # Per-atom form factors from the species labels, in the same
            # (possibly permuted) atom order.
            spc_chunk = tbl["all_spc"]
            if order_np is not None:
                spc_chunk = spc_chunk[order_np]
            f0_params_host = np.zeros((N_chunk, 11), dtype=np.float32)
            f0_zero_host = np.zeros(N_chunk, dtype=np.float32)
            anom_host = np.zeros(N_chunk, dtype=np.complex64)
            for el in np.unique(spc_chunk):
                el_s = str(el)
                mask_np = (spc_chunk == el_s)
                f0p = db_f0.get(el_s)
                if f0p is not None:
                    f0_params_host[mask_np] = f0p
                    f0_zero_host[mask_np] = f0_zero_lookup.get(el_s, 0.0)
                if el_s in anom_lookup:
                    anom_host[mask_np] = anom_lookup[el_s]
            f0_params_chunk = cp.asarray(f0_params_host)
            f0_zero_chunk = cp.asarray(f0_zero_host)
            anom_chunk = cp.asarray(anom_host)
            del f0_params_host, f0_zero_host, anom_host, tbl

            kx_chunk = cp.full((N_chunk,), k_in_x, dtype=cp.float32)
            ky_chunk = cp.full((N_chunk,), k_in_y, dtype=cp.float32)
            kz_chunk = cp.full((N_chunk,), k_in_z, dtype=cp.float32)

            # Scatter sub-chunks keep the launch size bounded for jumbo chunks.
            for c_start in range(0, N_chunk, SCATTER_CHUNK):
                c_end = min(c_start + SCATTER_CHUNK, N_chunk)
                nA_sub = c_end - c_start
                amp_M_slice = cp.ascontiguousarray(amps_g[c_start:c_end]).reshape(-1)
                kern(
                    grid2d, block2d,
                    (
                        np.int32(nA_sub),
                        kx_chunk[c_start:c_end],
                        ky_chunk[c_start:c_end],
                        kz_chunk[c_start:c_end],
                        px_chunk[c_start:c_end],
                        py_chunk[c_start:c_end],
                        pz_chunk[c_start:c_end],
                        amp_M_slice,
                        anom_chunk[c_start:c_end],
                        f0_params_chunk[c_start:c_end],
                        f0_zero_chunk[c_start:c_end],
                        xg_, yg_, zg_,
                        dfield_,
                        np.int32(Ny), np.int32(Nz),
                        remove_forward_flag,
                        apply_polarization_flag,
                        apply_decay_flag,
                        pol_rate,
                        apply_analyser_flag, analyser_kind_flag,
                        centre_x_f, centre_y_f, centre_z_f,
                        accept_angle_f, darwin_hw_f,
                        g_vecs_,
                        apply_origin_flag,
                        org_d[(c_start // _kernel_chunk) * 3:],
                        _phasor(xg_, yg_, zg_),
                    ) + _ow_args()
                )
                cp.cuda.stream.get_current_stream().synchronize()
                del amp_M_slice

            del f0_params_chunk, f0_zero_chunk, anom_chunk, org_d, amps_g
            del px_chunk, py_chunk, pz_chunk
            del kx_chunk, ky_chunk, kz_chunk
            cp.get_default_memory_pool().free_all_blocks()
            with progress_lock:
                progress["chunks"] += 1
                progress["atoms"] += N_chunk

        def _record_pass2():
            n_fast, n_all = int(progress.get("fast", 0)), int(progress["chunks"])
            if 0 < n_fast < n_all:
                self._log("verbose", f"[beam] dynamical pass 2: {n_all - n_fast} of {n_all} chunks "
                                     f"declined by the fast kernel, run on the general kernel")
            if diag is not None:
                diag["pass2"] = dict(fast_info, kernel=("general" if n_fast == 0 else
                                                        "fast_multi" if n_fast == n_all else "mixed"),
                                     chunks_fast=n_fast, chunks=n_all, reason=fast_why,
                                     distance=dist_mode["mode"], series_terms=dist_mode["N"])

        def _release_stores():
            nonlocal env_store, env_store_R
            env_store = None
            env_store_R = None
            for pth in (env_path, env_path_R):
                if pth is not None:
                    try:
                        os.remove(pth)
                    except OSError:
                        pass

        # ---------------- 7b. Multi-GPU dispatch (optional) ----------------
        # chunk_ids are partitioned round-robin across the GPUs and pass 2
        # runs on each in a thread (the envelope store is host-resident, so
        # every device gathers from it).  The LS sum is additive over atom
        # partitions; summing the partial detector arrays reproduces the
        # single-GPU result up to FP32 reduction order.
        try:
            n_gpus_avail = int(cp.cuda.runtime.getDeviceCount())
        except Exception:
            n_gpus_avail = 1
        if multi_gpu and n_gpus is not None:
            n_gpus_use = int(min(max(1, n_gpus), n_gpus_avail))
        elif multi_gpu:
            n_gpus_use = max(1, n_gpus_avail)
        else:
            n_gpus_use = 1

        if n_gpus_use > 1 and len(chunk_ids) > 1:
            shards = [[] for _ in range(n_gpus_use)]
            for i, cid in enumerate(chunk_ids):
                shards[i % n_gpus_use].append(cid)
            partial_results = [None] * n_gpus_use

            def _ls_worker(dev_id, my_chunks, result_index):
                if not my_chunks:
                    partial_results[result_index] = np.zeros((Nz, Ny), dtype=np.complex64)
                    return
                cp.cuda.Device(dev_id).use()
                _kern = self.build_interaction_kernel(
                    series_terms=self._series_terms,
                    force_mode=("series" if self._global_use_series else "exact"),
                    m_beams=M,
                    **ow_kw,
                )
                _g_vecs_d = cp.asarray(g_vecs_host.ravel())
                _xg = cp.asarray((mp[0, :].astype(np.float32) / 1e10))
                _yg = cp.asarray((mp[1, :].astype(np.float32) / 1e10))
                _zg = cp.asarray((mp[2, :].astype(np.float32) / 1e10))
                _dfield_gpu = cp.zeros((Ny * Nz,), dtype=cp.complex64)
                for cid in my_chunks:
                    _ls_chunk(cid, _kern, _xg, _yg, _zg, _dfield_gpu, _g_vecs_d)
                partial_results[result_index] = _dfield_gpu.reshape((Nz, Ny)).get()
                del _dfield_gpu, _xg, _yg, _zg, _g_vecs_d
                cp.get_default_memory_pool().free_all_blocks()

            self._run_gpu_workers([(gid, _ls_worker, (gid, shards[gid], gid)) for gid in range(n_gpus_use)],
                                  "dynamical pass 2")

            final_result = np.zeros((Nz, Ny), dtype=np.complex64)
            for pr in partial_results:
                final_result += pr
            del dfield_gpu, xg, yg, zg, g_vecs_d
            phz_dev.clear()
            cp.get_default_memory_pool().free_all_blocks()
            _release_stores()
            self._log("normal",
                      f"[beam] dynamical LS pass: {progress['chunks']} chunks, "
                      f"{progress['atoms']} atoms on {n_gpus_use} GPUs")
            _record_pass2()
            if offset is not None:
                final_result -= offset
            return final_result

        # ---------------- 7c. Single-GPU pass 2 (default) -------------------
        for cid in chunk_ids:
            _ls_chunk(cid, interaction_kernel, xg, yg, zg, dfield_gpu, g_vecs_d)
        self._log("normal",
                  f"[beam] dynamical LS pass: {progress['chunks']} chunks, "
                  f"{progress['atoms']} atoms")
        _record_pass2()

        final_result = dfield_gpu.reshape((Nz, Ny)).get()

        del dfield_gpu, xg, yg, zg
        del g_vecs_d
        phz_dev.clear()
        cp.get_default_memory_pool().free_all_blocks()
        _release_stores()

        if offset is not None:
            final_result -= offset
        return final_result
    # -------------------------------------

    @staticmethod
    def _next_pow_two(n) -> int:
        """
        Smallest power of two that is >= n (1 for n < 1).
        """
        n_int = int(np.ceil(n))
        if n_int < 1:
            return 1
        return 1 << (n_int - 1).bit_length()

    @staticmethod
    def _choose_optimal_pad(
        Ny: int, Nz: int, dy: float, dz: float,
        wavelength: float, z: float,
        safety: float = 1.1,
        enforce_pow2: bool = True,
        min_pad_factor: float = 1.0,
    ):
        """
        Symmetric padding sizes for angular-spectrum propagation so nothing
        wraps around after distance |z|.

        Sampling supports sin(theta_max) = min(1, lambda / (2*d)) per axis; the
        half-padding is |z| * tan(theta_max), converted to pixels, scaled by
        ``safety`` and optionally rounded up to a power of two.

        Args:
            Ny, Nz (int): Original sizes along Y (horizontal) and Z (vertical).
            dy, dz (float): Pixel sizes in metres.
            wavelength (float): Wavelength in metres.
            z (float): Propagation distance in metres.
            safety (float): Multiplicative safety factor on the padding.
            enforce_pow2 (bool): Round padded sizes up to a power of two.
            min_pad_factor (float): Minimum growth factor applied to Ny and Nz
                regardless of geometry.

        Returns:
            tuple[int, int]: (Ny_pad, Nz_pad).
        """
        zabs = abs(float(z))
        if zabs == 0.0:
            Ny2 = max(int(np.ceil(Ny * min_pad_factor)), Ny)
            Nz2 = max(int(np.ceil(Nz * min_pad_factor)), Nz)
            if enforce_pow2:
                Ny2 = beam._next_pow_two(Ny2)
                Nz2 = beam._next_pow_two(Nz2)
            return int(Ny2), int(Nz2)

        # Sampling-limited maximum angles
        sry = min(1.0, float(wavelength) / (2.0 * float(dy)))
        srz = min(1.0, float(wavelength) / (2.0 * float(dz)))
        # Avoid tan(pi/2) by clamping
        sry = min(sry, 0.999999)
        srz = min(srz, 0.999999)

        # Cap tangent to prevent runaway padding when pixel_size < lambda/2
        tany = min(sry / np.sqrt(max(1e-18, 1.0 - sry * sry)), 2.0)
        tanz = min(srz / np.sqrt(max(1e-18, 1.0 - srz * srz)), 2.0)

        pad_y_m = safety * zabs * tany
        pad_z_m = safety * zabs * tanz

        pad_y_px = int(np.ceil(pad_y_m / float(dy)))
        pad_z_px = int(np.ceil(pad_z_m / float(dz)))

        Ny2 = Ny + 2 * pad_y_px
        Nz2 = Nz + 2 * pad_z_px

        Ny2 = max(Ny2, int(np.ceil(Ny * min_pad_factor)))
        Nz2 = max(Nz2, int(np.ceil(Nz * min_pad_factor)))

        # Cap padded dimensions to prevent GPU OOM from pow2 rounding
        max_padded_dim = 8192
        Ny2 = min(Ny2, max_padded_dim)
        Nz2 = min(Nz2, max_padded_dim)

        if enforce_pow2:
            Ny2 = beam._next_pow_two(Ny2)
            Nz2 = beam._next_pow_two(Nz2)

        return int(Ny2), int(Nz2)

    @staticmethod
    def _alias_free_step(Ny, Nz, dy, dz, wavelength, z, pad_factor=1.0):
        """
        Largest single propagation step the padded grid samples without
        aliasing the transfer function.

        The angular-spectrum propagator exp(i z sqrt(k^2 - kt^2)) is sampled
        adequately on a grid of N points at pitch d only while
        |z| <= z_max = N d^2 / lambda (the Nyquist distance of the transfer
        function). N is the PADDED size from _choose_optimal_pad for the full
        distance: with unconstrained geometric padding N grows with |z| and
        z_max always exceeds |z|, so a single step results; only when the
        padded size hits the 8192-pixel cap does z_max fall below |z| and the
        distance has to be split into ceil(|z| / z_max) sub-steps.

        Args:
            Ny, Nz (int): Unpadded field sizes along Y and Z.
            dy, dz (float): Pixel sizes in metres.
            wavelength (float): Wavelength in metres.
            z (float): Propagation distance in metres.
            pad_factor (float): Minimum padding factor passed to
                _choose_optimal_pad.

        Returns:
            float: z_max in metres (inf when the padded grid is alias-free for
            any distance, i.e. when dy or dz is zero).
        """
        Ny2, Nz2 = beam._choose_optimal_pad(
            int(Ny), int(Nz), float(dy), float(dz), float(wavelength), float(z),
            safety=1.1, enforce_pow2=True, min_pad_factor=max(1.0, float(pad_factor))
        )
        zy = Ny2 * float(dy) ** 2 / float(wavelength)
        zz = Nz2 * float(dz) ** 2 / float(wavelength)
        return float(min(zy, zz)) if (zy > 0 and zz > 0) else float('inf')

    @staticmethod
    def _propagator_phases(k, z, k_g_axis, k_g_perp_y, k_g_perp_z):
        """
        Parts of the carrier-subtracted propagator uniform over the spectrum,
        in double (rad/m, m): kz0 = sqrt(k^2 - |k_g_perp|^2) (0 for an
        evanescent carrier), the q = 0 phase z*(kz0 - k_g_axis) and the
        evanescent phase -z*k_g_axis, both reduced to [-pi, pi].

        Returns:
            tuple: (kz0, phase0, phase_ev) as numpy float32 kernel arguments.
        """
        k, z, a = float(k), float(z), float(k_g_axis)
        py, pz = float(k_g_perp_y), float(k_g_perp_z)
        kz0 = math.sqrt(max(k * k - (py * py + pz * pz), 0.0))
        two_pi = 2.0 * math.pi
        return (np.float32(kz0), np.float32(math.remainder(z * (kz0 - a), two_pi)),
                np.float32(math.remainder(-z * a, two_pi)))

    @staticmethod
    def build_propagation_multiplier_kernel():
        """
        Build a CUDA kernel that multiplies a spectrum in place by the exact
        free-space propagator with the beam's carrier subtracted:
            H = exp(+i*z*(sqrt(k^2 - kyt^2 - kzt^2) - k_g_axis))    [propagating]
            H = exp(-|z|*sqrt(kyt^2 + kzt^2 - k^2) - i*z*k_g_axis)  [evanescent]
        with (kyt, kzt) = (ky + k_g_perp_y, kz + k_g_perp_z).

        Forward beam: k_g_axis=k, k_g_perp=0, giving phase z*(sqrt(k^2-kt^2)-k).
        Bragg beam: k_g_axis=k_g.axis, k_g_perp=(k_g.e_y, k_g.e_z).  The chi_h
        map's exp(-i*2*pi*G_h.r) carrier stays consistent across slices and E_g
        builds up coherently.

        The parts uniform over the spectrum, the carrier's q = 0 phase
        z*(kz0 - k_g_axis) with kz0 = sqrt(k^2 - |k_g_perp|^2) and the
        evanescent phase -z*k_g_axis, come from the caller in double, reduced
        mod 2 pi (_propagator_phases); the kernel forms only the q part in
        fp32.

        Returns:
            cupy.RawKernel: Kernel named "prop_mul_kernel".
        """
        dev = int(cp.cuda.Device().id)
        if dev in _PROP_KERNEL_CACHE:
            return _PROP_KERNEL_CACHE[dev]
        src = r'''
        #ifndef __CUDACC_RTC__
        #include <math.h>
        #endif

        extern "C" __global__
        void prop_mul_kernel(
            const float* __restrict__ ky,   // length Ny   [rad/m]
            const float* __restrict__ kz,   // length Nz   [rad/m]
            const float  k,                 // 2*pi/lambda [rad/m]
            const float  z,                 // propagation [m]
            const int    Ny,
            const int    Nz,
            float2* __restrict__ F,         // spectrum (Nz*Ny), row-major
            const float  k_g_perp_y,        // beam k along y of beam grid [rad/m]
            const float  k_g_perp_z,        // beam k along z of beam grid [rad/m]
            const float  kz0,               // sqrt(k^2 - |k_g_perp|^2), 0 if evanescent [rad/m]
            const float  phase0,            // z*(kz0 - k_g_axis) mod 2 pi [rad]
            const float  phase_ev)          // -z*k_g_axis mod 2 pi [rad]
        {
            int ix = blockIdx.x * blockDim.x + threadIdx.x;
            int iy = blockIdx.y * blockDim.y + threadIdx.y;
            if (ix >= Ny || iy >= Nz) return;

            const int idx = iy * Ny + ix;

            const float kyv = ky[ix];
            const float kzv = kz[iy];

            // Exact propagator with the beam's own carrier subtracted: (ky, kz)
            // is the envelope's deviation from carrier k_g, so the total
            // transverse k is (ky + k_g_perp_y, kz + k_g_perp_z) and the axial
            // component is sqrt(k^2 - kt^2); subtracting k_g_axis leaves the
            // envelope phase.  Bragg beam: the q = 0 phase ~ (k - k_g_axis) z =
            // -2*pi*G_h_axis*z cancels chi_h's per-slice DC phase advance so E_g
            // builds coherently.
            const float kyt = kyv + k_g_perp_y;
            const float kzt = kzv + k_g_perp_z;
            const float kx2 = k * k - (kyt * kyt + kzt * kzt);

            // phase0 is the q = 0 phase, formed in double by the caller: fp32
            // cannot carry it (ulp(k) is ~4e-7 rad/A at 1.5 A, and a Bragg
            // carrier's two ~1e10 rad/m terms cancel to ~1e4).  The q part
            // z*(sqrt(k^2 - kt^2) - kz0) is formed as
            // -z*(kt^2 - |k_g_perp|^2) / (sqrt(k^2 - kt^2) + kz0) with
            // kt^2 - |k_g_perp|^2 = ky*(2 k_g_perp_y + ky) + kz*(2 k_g_perp_z + kz),
            // which keeps full relative precision; forward beam:
            // -z*kt^2 / (sqrt(k^2 - kt^2) + k).  An evanescent carrier (kz0 = 0)
            // takes z*sqrt(k^2 - kt^2) directly.
            float phase, amp;
            if (kx2 >= 0.0f) {
                const float sq = sqrtf(kx2);
                float dph;
                if (kz0 > 0.0f) {
                    const float num = kyv * (2.0f * k_g_perp_y + kyv)
                                    + kzv * (2.0f * k_g_perp_z + kzv);
                    dph = -z * num / (sq + kz0);
                } else {
                    dph = z * sq;
                }
                phase = phase0 + dph;
                amp   = 1.0f;
            } else {
                amp   = expf(-fabsf(z) * sqrtf(-kx2));
                phase = phase_ev;
            }

            const float cph = cosf(phase);
            const float sph = sinf(phase);

            float2 G = F[idx];
            const float hr = amp * cph;
            const float hi = amp * sph;

            float2 out;
            out.x = G.x * hr - G.y * hi;
            out.y = G.x * hi + G.y * hr;

            F[idx] = out;
        }
        ''';

        # Strict compilers want ASCII-only source.
        src = src.encode('ascii', 'backslashreplace').decode('ascii')

        mod = hardware.raw_module(src)
        kern = mod.get_function('prop_mul_kernel')
        _PROP_KERNEL_CACHE[dev] = kern
        return kern

    @staticmethod
    def compile_propagation_multiplier_cffi():
        """
        CPU (CFFI) propagation multiplier for angular-spectrum steps.  Multiplies
        a complex spectrum F (row-major Nz x Ny) in place by the propagator
        with the carrier exp(i k z) removed, as the GPU kernel does:
            propagating:  H = exp(+i*z*(sqrt(k^2 - kt^2) - k))
            evanescent:   H = exp(-|z|*sqrt(kt^2 - k^2) - i*z*k)

        Returns:
            tuple: (ffi, lib); call lib.prop_mul_cpu(Ny, Nz, ky, kz, k, z, F).
        """
        if "prop" in _CFFI_CACHE:
            return _CFFI_CACHE["prop"]
        source = r'''
        #include <math.h>

        void prop_mul_cpu(
            const int      Ny,
            const int      Nz,
            const float*   ky,    /* rad/m, length Ny */
            const float*   kz,    /* rad/m, length Nz */
            const float    k,     /* 2*pi/lambda */
            const float    z,     /* meters */
            float*         F)     /* spectrum (Nz*Ny) complex64, row-major, interleaved re/im */
        {
            const float az = fabsf(z);
            for (int iy = 0; iy < Nz; ++iy) {
                const float kzv = kz[iy];
                for (int ix = 0; ix < Ny; ++ix) {
                    const float kyv = ky[ix];
                    const float kt2 = kyv*kyv + kzv*kzv;
                    const float kx2 = k*k - kt2;

                    /* Envelope phase z*(sqrt(k^2-kt^2) - k) in the form
                       -z*kt^2/(sqrt(k^2-kt^2) + k), which keeps full fp32
                       relative precision; the direct difference does not.
                       The evanescent carrier phase is reduced in double. */
                    float phase, amp;
                    if (kx2 >= 0.0f) {
                        phase = -z * kt2 / (sqrtf(kx2) + k);
                        amp   = 1.0f;
                    } else {
                        phase = (float)fmod(-(double)z * (double)k, 6.283185307179586);
                        amp   = expf(-az * sqrtf(-kx2));
                    }

                    const float hr = amp * cosf(phase);
                    const float hi = amp * sinf(phase);
                    const int idx = 2 * (iy * Ny + ix);
                    const float gr = F[idx], gi = F[idx + 1];
                    F[idx]     = gr * hr - gi * hi;
                    F[idx + 1] = gr * hi + gi * hr;
                }
            }
        }
        ''';

        ffi = FFI()
        ffi.cdef('void prop_mul_cpu(int,int,const float*,const float*,float,float,'
                'float*);')
        lib = hardware.cffi_verify(ffi, source, "prop_mul_cpu",
                                   extra_compile_args=_cffi_compile_args())
        _CFFI_CACHE["prop"] = (ffi, lib)
        return ffi, lib
    
    @staticmethod
    def _safe_bincount_gpu(idxs, weights, size, dtype=None):
        """
        CuPy bincount that tolerates empty inputs and drops non-finite or
        out-of-range indices.

        Args:
            idxs: Index array; None or empty returns zeros.
            weights: Weights summed per bin; None counts occurrences.
            size (int): Length of the output histogram.
            dtype: Output dtype; defaults to the weights dtype, or float32.

        Returns:
            cupy.ndarray: Histogram of length ``size``.
        """
        if cp is None:
            raise RuntimeError("CuPy is required for _safe_bincount_gpu")

        if size <= 0:
            return cp.zeros((0,), dtype=cp.float32 if dtype is None else dtype)

        if idxs is None or int(getattr(idxs, "size", 0)) == 0:
            return cp.zeros((size,), dtype=cp.float32 if dtype is None else dtype)

        idxs = cp.asarray(idxs)

        # Drop non-finite indices
        m = cp.isfinite(idxs)
        if not bool(m.all()):
            idxs = idxs[m]
            if weights is not None:
                weights = cp.asarray(weights)[m]
        idxs = idxs.astype(cp.int64, copy=False)

        if idxs.size == 0:
            return cp.zeros((size,), dtype=cp.float32 if dtype is None else dtype)

        # Keep only indices in range [0, size)
        m = (idxs >= 0) & (idxs < size)
        if not bool(m.all()):
            idxs = idxs[m]
            if weights is not None:
                weights = cp.asarray(weights)[m]

        if idxs.size == 0:
            return cp.zeros((size,), dtype=cp.float32 if dtype is None else dtype)

        if dtype is None:
            dtype = (weights.dtype if weights is not None else cp.float32)

        if weights is None:
            out = cp.bincount(idxs, minlength=size)
            return out.astype(dtype, copy=False) if out.dtype != dtype else out
        else:
            weights = cp.asarray(weights).astype(dtype, copy=False)
            return cp.bincount(idxs, weights=weights, minlength=size)
    # -------------------------------------

    ## Main Functions
    # -------------------------------------
    # Kinematic scattering
    def precompute_depth_ein_all_chunks(
        self,
        sample,
        stage,
        use_gpu=True,
        ein_cache_dir=None,
        recompute_cache=False,
        kernel_radius=0,
        chunk_ids=None
    ):
        """
        Precompute per-atom entrance amplitudes Ein for each chunk and cache them.

        Each chunk is stage-transformed, sampled against the beam grid, and
        written to ``ein_chunk_{cid}_{hash}.npz`` (array "ein", shape (N_atoms,)).
        The hash covers beam, stage, grid, and the global depth window
        [s_min, s_max] along the beam, so an entry is only reused for an
        identical setup.

        Args:
            sample: Exposes chunk_total and load_chunk_positions(cid, use_gpu)
                -> (Ni, 3) Angstrom.
            stage: rotation (3x3) and translation (3,).
            use_gpu: Use the GPU path when CuPy is available.
            ein_cache_dir: Cache directory; defaults to <self.directory>/ein_cache.
            recompute_cache: Overwrite existing cache entries.
            kernel_radius: Gaussian blur radius in pixels for phi and tau when
                building A(u,v); 0 disables.
            chunk_ids: Chunk IDs to process; default is all chunks 1..chunk_total.

        Returns:
            tuple[str, str]: (cache_dir, cache_key_hash).

        Notes:
            The GPU path uses pinned memory and a ring of CUDA streams per GPU
            to overlap H2D, compute, D2H, and disk writes; the CPU path uses a
            thread pool for the NPZ writes.
        """
        import hashlib, threading
        from concurrent.futures import ThreadPoolExecutor, as_completed

        use_gpu = bool(use_gpu and (cp is not None))

        if sample.chunk_total is None or int(sample.chunk_total) == 0:
            raise ValueError("No chunks to precompute Ein for.")

        if chunk_ids is None:
            chunk_ids = list(range(1, int(sample.chunk_total) + 1))
        else:
            chunk_ids = list(chunk_ids)

        s_min, s_max = self._compute_global_depth_bounds(sample, stage)

        # A(u,v) is computed once and shared by every chunk.
        if use_gpu:
            A_beam_np = self._compute_beam_column_A_map_gpu(sample, stage, kernel_radius=kernel_radius)
        else:
            A_beam_np = self._compute_beam_column_A_map_cpu(sample, stage, kernel_radius=kernel_radius)

        # Cache key covers beam, stage, grid, and depth window.
        key_hash = self._ein_cache_key(sample, stage, s_min, s_max, kernel_radius)
        cache_dir = ein_cache_dir or os.path.join(self.directory, "ein_cache")
        os.makedirs(cache_dir, exist_ok=True)

        # Skip chunks already cached unless asked to recompute.
        to_do = []
        if recompute_cache:
            to_do = chunk_ids
        else:
            for cid in chunk_ids:
                p = os.path.join(cache_dir, f"ein_chunk_{cid}_{key_hash}.npz")
                if not os.path.isfile(p):
                    to_do.append(cid)

        if not to_do:
            return cache_dir, key_hash

        # CPU path: numpy Ein plus a small saver pool for the NPZ writes.
        if not use_gpu:
            tau_np = (-np.log(np.abs(A_beam_np) + np.float32(1e-20))).astype(np.float32)
            phi_np = np.angle(A_beam_np).astype(np.float32)
            E0_np  = self._beam_E0_map.astype(np.complex64)
            e1     = self._beam_e1.astype(np.float32)
            e2     = self._beam_e2.astype(np.float32)
            khat   = (self._direction / np.linalg.norm(self._direction)).astype(np.float32)
            du     = float(self._beam_du)
            dv     = float(self._beam_dv)
            uc     = float(self._beam_uc)
            vc     = float(self._beam_vc)
            R_np   = np.asarray(stage.rotation, dtype=np.float32)
            T_np   = np.asarray(stage.translation, dtype=np.float32)

            save_threads = int(os.getenv("BEAM_EIN_SAVE_THREADS", "2"))
            with ThreadPoolExecutor(max_workers=max(1, save_threads)) as saver:
                futures = []
                for cid in to_do:
                    cache_path = os.path.join(cache_dir, f"ein_chunk_{cid}_{key_hash}.npz")
                    pos = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32)
                    if pos.size == 0:
                        futures.append(saver.submit(np.savez_compressed, cache_path, ein=np.zeros((0,), np.complex64)))
                        continue
                    pos = pos @ R_np.T
                    pos = pos + T_np
                    ein_np = self._ein_bilinear_cpu(
                        pos_np=pos, tau=tau_np, phi=phi_np, E0=E0_np,
                        e1=e1, e2=e2, khat=khat, du=du, dv=dv, uc=uc, vc=vc,
                        s_min=s_min, s_max=s_max
                    ).astype(np.complex64)
                    futures.append(saver.submit(np.savez_compressed, cache_path, ein=ein_np))
                for f in as_completed(futures):
                    _ = f.result()
            return cache_dir, key_hash

        # ---------------- GPU streaming path ----------------

        # Host copies of the static maps; each device gets its own copy.
        tau_host = (-np.log(np.abs(A_beam_np) + np.float32(1e-20))).astype(np.float32)
        phi_host = np.angle(A_beam_np).astype(np.float32)
        E0_host  = self._beam_E0_map.astype(np.complex64)
        e1_host  = self._beam_e1.astype(np.float32)
        e2_host  = self._beam_e2.astype(np.float32)
        khat_host= (self._direction / np.linalg.norm(self._direction)).astype(np.float32)
        R_host   = np.asarray(stage.rotation, dtype=np.float32)
        T_host   = np.asarray(stage.translation, dtype=np.float32)

        try:
            devices = hardware.gpu_devices() or [0]
        except Exception:
            devices = [0]
        n_gpus = len(devices)
        streams_per_gpu, save_threads = hardware.ein_cache_slots(sample.max_chunk_atoms())

        # Deal chunks across GPUs in proportion to their measured speed.
        shards = [[to_do[i] for i in part]
                  for part in hardware.split_round_robin(len(to_do), devices)]

        # The saver holds the pinned buffer alive until the write has finished.
        def _save_npz_keepalive(path, arr_view, pinned_mem):
            try:
                np.savez_compressed(path, ein=np.asarray(arr_view, dtype=np.complex64))
            except Exception:
                np.savez(path, ein=np.asarray(arr_view, dtype=np.complex64))

        savers = {}

        def gpu_worker(dev_id, my_chunks):
            if not my_chunks:
                return
            cp.cuda.Device(devices[dev_id]).use()

            tau_g = cp.asarray(tau_host)
            phi_g = cp.asarray(phi_host)
            E0_g  = cp.asarray(E0_host)
            e1g   = cp.asarray(e1_host)
            e2g   = cp.asarray(e2_host)
            khatg = cp.asarray(khat_host)
            Rg    = cp.asarray(R_host)
            Tg    = cp.asarray(T_host)

            if getattr(self, "_ein_kernel", None) is None:
                self._ein_kernel = self.build_ein_sampler_kernel()

            # Stream ring; each slot holds one in-flight chunk.
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(streams_per_gpu)]
            slot_event = [None] * streams_per_gpu
            slot_chunk = [None] * streams_per_gpu
            slot_devout= [None] * streams_per_gpu
            slot_host_mem = [None] * streams_per_gpu
            slot_host_view= [None] * streams_per_gpu

            from concurrent.futures import ThreadPoolExecutor, as_completed
            saver = ThreadPoolExecutor(max_workers=save_threads)
            savers[dev_id] = saver
            save_futs = []

            # Wait for the slot's copy-back, then hand the buffer to the saver.
            def flush_slot(idx, cache_dir_local):
                ev = slot_event[idx]
                if ev is None:
                    return
                ev.synchronize()
                cid = slot_chunk[idx]
                path = os.path.join(cache_dir_local, f"ein_chunk_{cid}_{key_hash}.npz")
                hv = slot_host_view[idx]
                pm = slot_host_mem[idx]
                save_futs.append(saver.submit(_save_npz_keepalive, path, hv, pm))
                slot_event[idx] = None
                slot_chunk[idx] = None
                slot_devout[idx]= None
                slot_host_mem[idx] = None
                slot_host_view[idx]= None

            for n, cid in enumerate(my_chunks):
                s_id = n % streams_per_gpu
                st = streams[s_id]

                # Slot still in flight from an earlier chunk: drain it first.
                if slot_event[s_id] is not None:
                    flush_slot(s_id, cache_dir)

                pos = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32)
                if pos.size == 0:
                    empty_path = os.path.join(cache_dir, f"ein_chunk_{cid}_{key_hash}.npz")
                    try:
                        np.savez_compressed(empty_path, ein=np.zeros((0,), np.complex64))
                    except Exception:
                        np.savez(empty_path, ein=np.zeros((0,), np.complex64))
                    continue

                with st:
                    pos_g = cp.asarray(pos)
                    pos_g = pos_g @ Rg.T
                    pos_g += Tg

                    ein_g = self._ein_for_positions_gpu_fast(
                        pos_g=pos_g,
                        tau_g=tau_g, phi_g=phi_g, E0_g=E0_g,
                        e1g=e1g, e2g=e2g, khat_g=khatg,
                        s_min=np.float32(s_min), s_max=np.float32(s_max),
                        stream=st
                    )

                    # Async D2H into pinned memory; the event marks completion.
                    nbytes = int(ein_g.size) * 8  # complex64
                    try:
                        pmem = cp.cuda.alloc_pinned_memory(nbytes)
                        h_view = np.frombuffer(pmem, dtype=np.complex64, count=ein_g.size)
                        dst_ptr = int(pmem.ptr)
                    except Exception:
                        # Pinned memory is capped well below RAM under WDDM;
                        # pageable memory works, the copy just completes
                        # synchronously.
                        h_view = np.empty(int(ein_g.size), dtype=np.complex64)
                        pmem = h_view
                        dst_ptr = int(h_view.ctypes.data)
                    cp.cuda.runtime.memcpyAsync(
                        dst_ptr,
                        int(ein_g.data.ptr),
                        nbytes,
                        cp.cuda.runtime.memcpyDeviceToHost,
                        st.ptr
                    )
                    ev = cp.cuda.Event()
                    ev.record(st)

                # Slot state for flush_slot.
                slot_event[s_id] = ev
                slot_chunk[s_id] = cid
                slot_devout[s_id]= ein_g
                slot_host_mem[s_id] = pmem
                slot_host_view[s_id]= h_view

                del pos, pos_g

            # Drain the remaining slots and wait for every save.
            for s_id in range(streams_per_gpu):
                if slot_event[s_id] is not None:
                    flush_slot(s_id, cache_dir)
            for f in as_completed(save_futs):
                _ = f.result()
            saver.shutdown(wait=True)

            del tau_g, phi_g, E0_g, e1g, e2g, khatg, Rg, Tg
            for st in streams:
                st.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            gc.collect()

        # A failed worker's saver finishes its queued writes before a rerun
        # rewrites the same chunk files.
        def guarded_worker(dev_id, my_chunks):
            try:
                gpu_worker(dev_id, my_chunks)
            finally:
                saver = savers.pop(dev_id, None)
                if saver is not None:
                    saver.shutdown(wait=True)

        self._run_gpu_workers([(devices[dev_id], guarded_worker, (dev_id, shards[dev_id]))
                               for dev_id in range(n_gpus)], "Ein precompute")
        cp.get_default_memory_pool().free_all_blocks()

        return cache_dir, key_hash
    
    # -------------------------------------------------------------------------
    # FP32 extended-precision helpers: NumPy mirrors of the kernel-side
    # ``two_prod_fma`` (Veltkamp-Dekker split).  They keep atom-table coordinate
    # conversion accurate in FP32 when positions reach sample scale (~10^7 A).
    # -------------------------------------------------------------------------
    @staticmethod
    def _two_prod_fp32(a, b):
        """
        Veltkamp-Dekker exact split of FP32 product ``a * b`` into ``(p, e)``.

        ``a*b == p + e`` at FP32 precision (so adding ``e`` to ``p`` in FP32
        recovers the un-rounded product).  Vectorized over NumPy or CuPy
        arrays (the array module of ``a``); each step is one IEEE operation,
        so both give the same bits.

        Args:
            a, b: Array-like, FP32-castable.

        Returns:
            tuple: ``(p, e)`` both float32, in the array module of ``a``.
        """
        xp = cp.get_array_module(a) if cp is not None else np
        SPLIT = np.float32(4097.0)  # 2**12 + 1; valid for FP32 (23-bit mantissa)
        a32 = xp.asarray(a, dtype=np.float32)
        b32 = xp.asarray(b, dtype=np.float32)
        p = (a32 * b32).astype(np.float32)
        ca = (SPLIT * a32).astype(np.float32)
        a_hi = (ca - (ca - a32)).astype(np.float32)
        a_lo = (a32 - a_hi).astype(np.float32)
        cb = (SPLIT * b32).astype(np.float32)
        b_hi = (cb - (cb - b32)).astype(np.float32)
        b_lo = (b32 - b_hi).astype(np.float32)
        e = ((((a_hi * b_hi - p).astype(np.float32) + a_hi * b_lo).astype(np.float32)
              + a_lo * b_hi).astype(np.float32) + a_lo * b_lo).astype(np.float32)
        return p, e

    @staticmethod
    def _two_sum_fp32(a, b):
        """
        Knuth's two-sum: split ``a + b`` into ``(s, e)`` such that ``a + b == s + e``
        exactly in FP32.  Vectorized over NumPy or CuPy arrays (the array
        module of ``a``).

        Args:
            a, b: Array-like, FP32-castable.

        Returns:
            tuple: ``(s, e)`` both float32, in the array module of ``a``.
        """
        xp = cp.get_array_module(a) if cp is not None else np
        a32 = xp.asarray(a, dtype=np.float32)
        b32 = xp.asarray(b, dtype=np.float32)
        s = (a32 + b32).astype(np.float32)
        bb = (s - a32).astype(np.float32)
        e = ((a32 - (s - bb)).astype(np.float32)
             + (b32 - bb).astype(np.float32)).astype(np.float32)
        return s, e

    @staticmethod
    def _auto_voxel_grid(
        g_vectors_invA,
        supercell_extent_A,
        NN_dist_A,
        dz_slice_A,
        *,
        safety=0.9,
        strict_nyquist=True,
        force_unconverged=False,
    ):
        """
        Determine the minimum-Nx voxel grid for the convergent regime.

        Bounds (master plan I.6):
            Lower:  dx > NN_dist / 3            (TSC stencil overlap)
            Upper:  dx < 1 / (2 * |g_max|)      (chi_g Nyquist for general crystals)

        Window-existence condition:  |g_max| * NN_dist < 3/2.

        Args:
            g_vectors_invA: Iterable of (3,) ndarrays in 1/Angstrom (no 2pi),
                including the forward beam (g=0).
            supercell_extent_A: (Lx, Ly, Lz) tuple in Angstrom.
            NN_dist_A: Nearest-neighbor distance in Angstrom.
            dz_slice_A: Requested z-slice thickness.
            safety: Multiplicative safety factor below the upper bound for
                strict mode (default 0.9).
            strict_nyquist: True for general/defected crystals; False for
                commensurate perfect supercells (aggressive mode).
            force_unconverged: If True, do not raise when the convergent window
                has collapsed; choose dx in the inverted range and emit a
                warning.

        Returns:
            tuple: ``(Nx, Ny, Nz_slices, dx_A, dy_A, dz_A, diagnostics_dict)``.

        Raises:
            RuntimeError: If the convergent window is empty AND
                ``force_unconverged`` is False AND ``strict_nyquist`` is True.
        """
        import math
        import warnings

        # |g_max| over (g_m - g_n) pairs
        gv = [np.asarray(g, dtype=np.float64) for g in g_vectors_invA]
        pair_mags = []
        for i, gi in enumerate(gv):
            for j, gj in enumerate(gv):
                if i != j:
                    pair_mags.append(float(np.linalg.norm(gi - gj)))
        g_max = max(pair_mags) if pair_mags else 1e-9

        dx_nyquist_upper = 1.0 / (2.0 * g_max)
        dx_tsc_lower = float(NN_dist_A) / 3.0

        window_collapsed = (dx_tsc_lower > dx_nyquist_upper)
        if window_collapsed and strict_nyquist and not force_unconverged:
            raise RuntimeError(
                f"_auto_voxel_grid: convergent window has collapsed for the "
                f"requested beam set + material. |g_max| = {g_max:.4f} 1/A, "
                f"NN_dist = {NN_dist_A:.4f} A, product = "
                f"{g_max * NN_dist_A:.3f} (must be < 1.5).\n"
                f"  Lower bound (TSC overlap):    dx > {dx_tsc_lower:.4f} A\n"
                f"  Upper bound (chi_g Nyquist):  dx < {dx_nyquist_upper:.4f} A\n"
                f"Suggested actions: (a) restrict to a lower-order reflection "
                f"such that |g| < {1.5/NN_dist_A:.4f} 1/A; (b) use a denser "
                f"material with NN_dist < {1.5/g_max:.4f} A; or (c) pass "
                f"force_unconverged=True to proceed at reduced accuracy "
                f"(rel_err typically 30-40% for h-coupling reflections)."
            )

        if strict_nyquist and not window_collapsed:
            dx_target = dx_nyquist_upper * float(safety)
            if dx_target < dx_tsc_lower:
                dx_target = dx_tsc_lower * 1.05
        elif window_collapsed:
            dx_target = 0.5 * (dx_tsc_lower + dx_nyquist_upper)
            warnings.warn(
                f"_auto_voxel_grid: proceeding with collapsed window at user "
                f"request. dx={dx_target:.4f} A is outside both bounds "
                f"[{dx_tsc_lower:.4f}, {dx_nyquist_upper:.4f}]. "
                f"Result will not be quantitatively converged.")
        else:
            # strict_nyquist=False: aggressive mode (commensurate perfect supercells)
            dx_target = float(NN_dist_A) * float(safety) * 0.5

        Lx, Ly, Lz = (float(v) for v in supercell_extent_A)
        Nx = max(1, int(math.ceil(Lx / dx_target)))
        Ny = max(1, int(math.ceil(Ly / dx_target)))
        Nz_slices = max(1, int(math.ceil(Lz / float(dz_slice_A))))
        dx = Lx / Nx
        dy = Ly / Ny

        diagnostics = {
            "g_max_invA": float(g_max),
            "NN_dist_A": float(NN_dist_A),
            "dx_nyquist_upper": float(dx_nyquist_upper),
            "dx_tsc_lower": float(dx_tsc_lower),
            "dx_target": float(dx_target),
            "dx_achieved": float(dx),
            "Nx": int(Nx), "Ny": int(Ny), "Nz_slices": int(Nz_slices),
            "in_convergent_regime": bool(
                (1.0 / (2.0 * dx)) > g_max and 3.0 * dx >= float(NN_dist_A)),
            "window_collapsed": bool(window_collapsed),
            "mode": "strict" if strict_nyquist else "aggressive",
        }
        return Nx, Ny, Nz_slices, dx, dy, float(dz_slice_A), diagnostics

    def _estimate_nearest_neighbor_distance(self, sample, n_samples=2048):
        """
        Estimate the nearest-neighbor distance in a chunked sample.

        Picks a few anchor atoms, extracts the atoms inside a small
        axis-aligned bounding box around each, and takes a brute-force
        pairwise minimum over that local set.  The box enforces spatial
        locality; the local set holds the anchor's true nearest neighbours
        for any atom storage order.

        Uniform random subsampling is unusable here: for N atoms with
        coordination number c, a random subset of size n contains ~2*n*c/N
        true NN pairs, ~10^-4 at N=10^8, n=2048, c=4.  The reported minimum
        then comes from accidental near-misses.  Measured 8.0 A on a Ge
        sample whose true NN is 2.45 A.

        Cost: O(N) for the mask, O(M^2) for the brute force, M the local set
        size (~10^3 for typical crystals in a 30 A box).  1-3 s at 10^8 atoms.

        Args:
            sample: chunked sample object with chunk_total chunks and
                load_chunk_positions(cid).
            n_samples: kept for backward compatibility; unused.

        Returns:
            float NN distance in Angstrom, or None if estimation fails.
        """
        try:
            chunk_total = int(sample.chunk_total or 0)
            if chunk_total == 0:
                return None
            try:
                first_chunk = sample.load_chunk_positions(1, use_gpu=False)
            except Exception:
                return None
            positions = np.asarray(first_chunk, dtype=np.float32)
            N = int(positions.shape[0])
            if N < 2:
                return None

            # Box half-edge for the local-neighbourhood selection.  15 A
            # holds ~10^3 atoms for any crystal (NN spans ~0.7-5 A across
            # materials), so the local brute force costs the same whatever
            # the sample size.
            R_box_A = 15.0
            # One anchor is exact for a bulk crystal.  A second covers the
            # case of an anchor landing on a surface atom or defect site.
            n_anchors = 2
            best_d2 = np.inf
            rng = np.random.default_rng(seed=0xBEEF)
            anchor_idx = rng.choice(N, size=min(n_anchors, N), replace=False)
            for ai in anchor_idx:
                anchor = positions[int(ai)]
                # Axis-aligned bounding-box mask (vectorized; one pass over N).
                mask = (
                    (np.abs(positions[:, 0] - anchor[0]) < R_box_A) &
                    (np.abs(positions[:, 1] - anchor[1]) < R_box_A) &
                    (np.abs(positions[:, 2] - anchor[2]) < R_box_A)
                )
                local = positions[mask]
                M = int(local.shape[0])
                if M < 2:
                    # Isolated anchor (sparse sample or surface atom); skip.
                    continue

                # Expand the box if the local set came out too sparse, as it
                # can for surface atoms or unusual crystals.
                if M < 8:
                    mask2 = (
                        (np.abs(positions[:, 0] - anchor[0]) < 4 * R_box_A) &
                        (np.abs(positions[:, 1] - anchor[1]) < 4 * R_box_A) &
                        (np.abs(positions[:, 2] - anchor[2]) < 4 * R_box_A)
                    )
                    local = positions[mask2]
                    M = int(local.shape[0])
                    if M < 2:
                        continue

                # Brute-force pairwise minimum on the local set.  M is ~10^3
                # for typical crystals, so O(M^2) is cheap here.
                if M <= 4096:
                    d2_mat = np.sum(
                        (local[:, None, :] - local[None, :, :]) ** 2, axis=-1)
                    np.fill_diagonal(d2_mat, np.inf)
                    d2_min = float(np.min(d2_mat))
                else:
                    # Local set larger than expected: use a scipy KD-tree if
                    # available, otherwise a block-wise pairwise pass.
                    try:
                        from scipy.spatial import cKDTree
                        tree = cKDTree(local)
                        d, _ = tree.query(local, k=2)
                        d_nn = d[:, 1]
                        d_nn = d_nn[np.isfinite(d_nn) & (d_nn > 0.0)]
                        d2_min = float(d_nn.min() ** 2) if d_nn.size else np.inf
                    except ImportError:
                        d2_min = np.inf
                        block = 256
                        for i in range(0, M, block):
                            Si = local[i:i + block]
                            d2 = np.sum(
                                (Si[:, None, :] - local[None, :, :]) ** 2, axis=-1)
                            upper = min(block, M - i)
                            for r in range(upper):
                                d2[r, i + r] = np.inf
                            db = float(np.min(d2))
                            if db < d2_min:
                                d2_min = db

                if d2_min < best_d2 and d2_min > 0.0:
                    best_d2 = d2_min

            if not np.isfinite(best_d2) or best_d2 <= 0.0:
                return None
            return float(np.sqrt(best_d2))
        except Exception:
            return None

    def _ein_cache_key(self, sample, stage, s_min, s_max, kernel_radius=0):
        """
        Hash naming one set of cached depth-dependent Ein files.

        Covers everything the cached values depend on: beam energy, direction,
        grid and profile, the stage pose, the depth window, the sample's chunk
        files (path, size, modification time) and its thermal settings, and
        the blur radius.  A sample regenerated in place or reloaded with other
        thermal parameters therefore gets new entries instead of stale ones.
        """
        import hashlib
        files = []
        sdir = str(getattr(sample, "directory", ""))
        names = getattr(sample, "_default_filenames", None)
        base, ext = os.path.splitext(str(names[0]) if names is not None else "atomic_positions.npy")
        for cid in range(1, int(getattr(sample, "chunk_total", 0) or 0) + 1):
            p = os.path.join(sdir, f"{base}_{cid}{ext}")
            try:
                st = os.stat(p)
                files.append([cid, int(st.st_size), int(st.st_mtime_ns)])
            except OSError:
                files.append([cid, None, None])
        temp = getattr(sample, "temp_params", None)
        key_obj = dict(
            E_eV=float(self._energy),
            lam=float(self._wavelength),
            direction=[float(x) for x in self._direction],
            stage_R=np.asarray(stage.rotation, dtype=float).round(7).tolist(),
            stage_T=[float(x) for x in np.asarray(stage.translation, dtype=float)],
            beam_size=[float(x) for x in self._beam_size],
            beam_samples=[int(self._beam_Ny), int(self._beam_Nz)],
            beam_profile=self._beam_profile,
            gauss_waist=[None if self._gauss_waist is None else float(self._gauss_waist[0]),
                         None if self._gauss_waist is None else float(self._gauss_waist[1])],
            s_min=float(s_min),
            s_max=float(s_max),
            sample_dir=os.path.abspath(sdir) if sdir else "",
            chunk_files=files,
            enable_temp=bool(getattr(sample, "enable_temp", False)),
            temp_params=None if temp is None else [str(x) for x in temp],
            thermal_expansion=bool(getattr(sample, "_thermal_expansion_enabled", False)),
            kernel_radius=int(kernel_radius),
        )
        return hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _prune_ein_cache(cache_dir, key_hash):
        """
        Delete cached Ein files whose hash differs from the current key.

        Every scan step has its own stage pose and therefore its own key, so
        without pruning a rocking scan would leave one full copy of the sample's
        Ein values per step on disk.
        """
        if not os.path.isdir(cache_dir):
            return
        for name in os.listdir(cache_dir):
            if name.startswith("ein_chunk_") and name.endswith(".npz") and key_hash not in name:
                try:
                    os.remove(os.path.join(cache_dir, name))
                except OSError:
                    pass

    def _compute_global_depth_bounds(self, sample, stage):
        """
        Front-to-back extent of the sample along the beam direction, in Angstrom.

        Each chunk is stage-transformed and projected onto the unit beam
        direction; the global min and max of that projection are returned.

        Args:
            sample: Exposes chunk_total and load_chunk_positions(cid, use_gpu=False).
            stage: rotation (3x3) and translation (3,).

        Returns:
            tuple[float, float]: (s_min, s_max) in Angstrom, or (0.0, 1.0) when
            the bounds are degenerate.
        """
        k_hat = (self._direction / np.linalg.norm(self._direction)).astype(np.float32)
        s_min = np.float32(np.inf)
        s_max = np.float32(-np.inf)

        R = np.asarray(stage.rotation, dtype=np.float32)
        T = np.asarray(stage.translation, dtype=np.float32)

        for cid in range(1, sample.chunk_total + 1):
            pos = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32)
            if pos.size == 0:
                continue
            pos = pos @ R.T
            pos += T
            s_vals = pos @ k_hat
            cur_min = np.min(s_vals)
            cur_max = np.max(s_vals)
            if cur_min < s_min: s_min = cur_min
            if cur_max > s_max: s_max = cur_max

        if not np.isfinite(s_min) or (s_max <= s_min):
            return 0.0, 1.0
        return float(s_min), float(s_max)

    def cpu_scatter_chunk_cffi(self, complied_code, ffi_obj, chunk_id, sample,
                            Ny, Nz, coords_x_m, coords_y_m, coords_z_m,
                            db_dict_f0_all, db_dict_f1f2_all, k_val,
                            stage, detector=None, remove_forward_component=False,
                            initial_amp_complex=None,
                            apply_polarization=False,
                            apply_spherical_decay=True,
                            positions_chunk=None,
                            species_chunk=None):
        """
        Kinematic scattering for one chunk on the CPU via the CFFI kernel.

        Builds the per-atom tables (f0 parameters, f0(0), anomalous f'+if'',
        entrance amplitudes), applies the stage transform, converts positions to
        metres, and calls the compiled C routine to accumulate the complex field.
        Geometry and phases are evaluated in double inside the kernel.

        Args:
            complied_code: CFFI module exposing compute_scattering_cffi.
            ffi_obj: CFFI FFI object for pointer casts.
            chunk_id (int): Chunk to process.
            sample: Provides load_chunk_species / load_chunk_positions.
            Ny, Nz (int): Detector width and height in pixels.
            coords_x_m, coords_y_m, coords_z_m: Flattened detector pixel
                coordinates in metres (float64), length Ny*Nz.
            db_dict_f0_all (dict): element -> f0 parameters (11,).
            db_dict_f1f2_all (dict): element -> table of [E, f1, f2].
            k_val (float): Wave number 2*pi/lambda in rad/m.
            stage: rotation (3x3) and translation (3,).
            detector: Unused; kept for API parity.
            remove_forward_component (bool): Subtract f0(0) from f0(Q).
            initial_amp_complex: Per-atom entrance amplitudes (complex64), or
                None for ones.
            apply_polarization (bool): Apply the polarization factor in the
                kernel (see _polarization_state).
            apply_spherical_decay (bool): Apply relative 1/R scaling.
            positions_chunk: Stage-transformed positions in Angstrom, (N, 3),
                if the caller already loaded them; None loads and transforms.
            species_chunk: Species labels for `positions_chunk`, same order;
                None loads the whole chunk's species from the sample.

        Returns:
            np.ndarray: complex64 field of shape (Nz, Ny).
        """
        species_chunk_np = (np.asarray(species_chunk) if species_chunk is not None
                            else sample.load_chunk_species(chunk_id, use_gpu=False))
        atom_count = int(species_chunk_np.shape[0])
        if atom_count == 0:
            return np.zeros((Nz, Ny), dtype=np.complex64)

        scattering_anom_np_real = np.zeros(atom_count, dtype=np.float32)
        scattering_anom_np_imag = np.zeros(atom_count, dtype=np.float32)
        f0_params_np            = np.zeros((atom_count, 11), dtype=np.float32)
        f0_zero_np              = np.zeros((atom_count,), dtype=np.float32)

        # Fill the per-atom tables element by element.
        f0_zero_dict = self._build_f0_zero_dict(db_dict_f0_all)
        unique_elements = pd.unique(species_chunk_np)
        for el in unique_elements:
            el = str(el)
            if el not in db_dict_f0_all:
                continue
            mask = (species_chunk_np == el)
            # Anomalous term f' - i f'' at this beam energy.
            table = db_dict_f1f2_all.get(el, None)
            if table is not None:
                cplx = self.anomalous_term(self._energy, table)
                scattering_anom_np_real[mask] = float(cplx.real)
                scattering_anom_np_imag[mask] = float(cplx.imag)
            f0_params_np[mask] = db_dict_f0_all[el]
            f0_zero_np[mask]   = float(f0_zero_dict.get(el, 0.0))

        # Stage transform, then double metres for the C kernel.
        if positions_chunk is None:
            positions_chunk = sample.load_chunk_positions(chunk_id, use_gpu=False).astype(np.float32)
            positions_chunk = positions_chunk @ stage.rotation.T
            positions_chunk += stage.translation
        positions_chunk_m = np.asarray(positions_chunk, dtype=np.float64) / 1e10
        if positions_chunk_m.shape[0] != atom_count:
            raise ValueError(f"positions/species size mismatch for chunk {chunk_id}")
        coords_x_m = np.ascontiguousarray(coords_x_m, dtype=np.float64)
        coords_y_m = np.ascontiguousarray(coords_y_m, dtype=np.float64)
        coords_z_m = np.ascontiguousarray(coords_z_m, dtype=np.float64)
        pol_deg, pol_ex, pol_ey, pol_ez = beam._polarization_state(self)

        if initial_amp_complex is None:
            amp_r = np.ones((atom_count,), dtype=np.float32)
            amp_i = np.zeros((atom_count,), dtype=np.float32)
        else:
            amp_r = np.asarray(np.real(initial_amp_complex), dtype=np.float32, order='C')
            amp_i = np.asarray(np.imag(initial_amp_complex), dtype=np.float32, order='C')
            if amp_r.shape[0] != atom_count:
                raise ValueError(f"initial_amp_complex size mismatch for chunk {chunk_id}")

        out_r = np.zeros(Ny*Nz, dtype=np.float32)
        out_i = np.zeros(Ny*Nz, dtype=np.float32)

        # C needs contiguous buffers.
        positions_chunk_m = np.ascontiguousarray(positions_chunk_m)
        f0_params_np      = np.ascontiguousarray(f0_params_np)
        f0_zero_np        = np.ascontiguousarray(f0_zero_np)
        s_anom_r          = np.ascontiguousarray(scattering_anom_np_real)
        s_anom_i          = np.ascontiguousarray(scattering_anom_np_imag)
        amp_r             = np.ascontiguousarray(amp_r)
        amp_i             = np.ascontiguousarray(amp_i)

        if complied_code is None:
            # No C compiler on this machine: the same arithmetic in NumPy.
            fwd_mode, win_np = self._forward_removal_args(remove_forward_component)
            out_r, out_i = beam._cpu_scatter_numpy(
                positions_chunk_m, f0_params_np, f0_zero_np, s_anom_r, s_anom_i,
                amp_r, amp_i, coords_x_m, coords_y_m, coords_z_m, float(k_val),
                int(fwd_mode), Ny, Nz, bool(apply_polarization),
                float(pol_deg), (float(pol_ex), float(pol_ey), float(pol_ez)),
                bool(apply_spherical_decay), out_r, out_i, window=win_np)
            return (out_r + 1j*out_i).reshape((Nz, Ny)).astype(np.complex64)

        positions_ptr = ffi_obj.cast("const double *", positions_chunk_m.ctypes.data)
        f0_params_ptr = ffi_obj.cast("const float *", f0_params_np.ctypes.data)
        f0_zero_ptr   = ffi_obj.cast("const float *", f0_zero_np.ctypes.data)
        s_anom_r_ptr  = ffi_obj.cast("const float *", s_anom_r.ctypes.data)
        s_anom_i_ptr  = ffi_obj.cast("const float *", s_anom_i.ctypes.data)
        amp_r_ptr     = ffi_obj.cast("const float *", amp_r.ctypes.data)
        amp_i_ptr     = ffi_obj.cast("const float *", amp_i.ctypes.data)
        coords_x_ptr  = ffi_obj.cast("const double *", coords_x_m.ctypes.data)
        coords_y_ptr  = ffi_obj.cast("const double *", coords_y_m.ctypes.data)
        coords_z_ptr  = ffi_obj.cast("const double *", coords_z_m.ctypes.data)
        out_r_ptr     = ffi_obj.cast("float *", out_r.ctypes.data)
        out_i_ptr     = ffi_obj.cast("float *", out_i.ctypes.data)

        fwd_mode, win_np = self._forward_removal_args(remove_forward_component)
        win_ptr = ffi_obj.cast("const double *", win_np.ctypes.data)
        status = complied_code.compute_scattering_cffi(
            atom_count,
            positions_ptr,
            f0_params_ptr,
            f0_zero_ptr,
            int(fwd_mode),
            win_ptr,
            s_anom_r_ptr,
            s_anom_i_ptr,
            amp_r_ptr,
            amp_i_ptr,
            Ny, Nz,
            coords_x_ptr, coords_y_ptr, coords_z_ptr,
            float(k_val),
            int(1 if apply_polarization else 0),
            float(pol_deg), float(pol_ex), float(pol_ey), float(pol_ez),
            int(1 if apply_spherical_decay else 0),
            out_r_ptr, out_i_ptr
        )
        if status != 0:
            raise MemoryError("compute_scattering_cffi could not allocate its work buffers")

        return (out_r + 1j*out_i).reshape((Nz, Ny)).astype(np.complex64)
    
    def interact_beam_cpu(
        self,
        sample,
        measurement_positions,
        measurement_shape,
        stage,
        detector=None,
        remove_forward_component=False,
        use_depth_ein=False,
        ein_cache_dir=None,
        recompute_cache=False,
        apply_polarization=False,
        apply_spherical_decay=True
    ):
        """
        Kinematic scattering on the CPU; returns the complex detector field.

        Chunks run in a thread pool. Each chunk gets per-atom scattering tables
        and entrance amplitudes (cached depth-dependent Ein, or E0 sampled on
        the beam grid), then the CFFI kernel accumulates its field.

        Args:
            sample: Exposes chunk_total, load_chunk_species(cid, use_gpu=False)
                -> (Ni,), and load_chunk_positions(cid, use_gpu=False)
                -> (Ni, 3) Angstrom.
            measurement_positions: (3, Ny*Nz) detector pixel positions in
                Angstrom (NumPy or CuPy).
            measurement_shape (tuple[int, int]): (Ny, Nz).
            stage: rotation (3x3) and translation (3,).
            detector: Unused; kept for parity with the GPU path.
            remove_forward_component (bool): Subtract f0(0) in the kernel. Keep
                this consistent with the transmission step so the forward term
                is not counted twice.
            use_depth_ein (bool): Use cached per-atom Ein; missing entries are
                precomputed first.
            ein_cache_dir: Directory for Ein cache files.
            recompute_cache (bool): Recompute Ein even if cached.
            apply_polarization (bool): Apply the polarization factor in the kernel.
            apply_spherical_decay (bool): Apply relative 1/R scaling in the kernel.

        Returns:
            np.ndarray: complex64 field of shape (Nz, Ny).
        """
        import hashlib
        Ny, Nz = measurement_shape

        db_dict_f0_all   = self.parse_f0_db_all('f0_WaasKirf.dat')
        db_dict_f1f2_all = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')

        # Wave number in rad/m.
        k_val = float(2.0 * np.pi / self._wavelength)

        # Detector coordinates on the host, in double metres.
        if cp is not None and isinstance(measurement_positions, cp.ndarray):
            measurement_positions = measurement_positions.get()
        coords_x_m = np.ascontiguousarray(measurement_positions[0, :].astype(np.float64) / 1e10)
        coords_y_m = np.ascontiguousarray(measurement_positions[1, :].astype(np.float64) / 1e10)
        coords_z_m = np.ascontiguousarray(measurement_positions[2, :].astype(np.float64) / 1e10)

        chunk_total = int(sample.chunk_total or 0)
        if chunk_total == 0:
            return np.zeros((Nz, Ny), dtype=np.complex64)

        # The depth window only matters for depth-dependent Ein.  E0-only
        # sampling multiplies it by zero, so the full CPU pass over the sample
        # is skipped then.
        s_min, s_max = (self._compute_global_depth_bounds(sample, stage)
                        if use_depth_ein else (0.0, 1.0))

        # Fill in any missing Ein cache entries.
        key_hash = None
        cache_dir = None
        if use_depth_ein:
            key_hash = self._ein_cache_key(sample, stage, s_min, s_max, 0)
            self._prune_ein_cache(ein_cache_dir or os.path.join(self.directory, "ein_cache"), key_hash)
            cache_dir = ein_cache_dir or os.path.join(self.directory, "ein_cache")
            os.makedirs(cache_dir, exist_ok=True)

            missing = []
            for cid in range(1, chunk_total + 1):
                p = os.path.join(cache_dir, f"ein_chunk_{cid}_{key_hash}.npz")
                if recompute_cache or (not os.path.isfile(p)):
                    missing.append(cid)
            if missing:
                self.precompute_depth_ein_all_chunks(
                    sample, stage,
                    use_gpu=(cp is not None),
                    ein_cache_dir=cache_dir,
                    recompute_cache=recompute_cache,
                    kernel_radius=0,
                    chunk_ids=missing
                )

        try:
            ffi_obj, complied_code = self.compile_compute_scattering_cffi()
        except hardware.CompilerUnavailable as exc:
            self._log("normal", f"[beam] {exc}")
            self._log("normal", "[beam] running the NumPy scattering kernel instead (slower).")
            ffi_obj, complied_code = None, None

        from concurrent.futures import ThreadPoolExecutor
        n_threads = hardware.cpu_threads()
        # Each task takes a slice of one chunk's atoms, so the threads share a
        # chunk instead of each holding a whole one; the slice size keeps the
        # per-atom tables of all threads inside the host budget.
        slice_atoms = hardware.cpu_slice_atoms(n_threads, Ny * Nz)

        # Zero tau/phi maps give plain E0 sampling when depth Ein is off.
        tau_zero = np.zeros((self._beam_Ny, self._beam_Nz), dtype=np.float32)
        phi_zero = np.zeros_like(tau_zero)
        E0_np    = self._beam_E0_map.astype(np.complex64)
        e1       = self._beam_e1.astype(np.float32)
        e2       = self._beam_e2.astype(np.float32)
        khat     = (self._direction / np.linalg.norm(self._direction)).astype(np.float32)
        du       = float(self._beam_du)
        dv       = float(self._beam_dv)
        uc       = float(self._beam_uc)
        vc       = float(self._beam_vc)

        def worker(chunk_id, s0, s1, chunk_pos, chunk_spc):
            # Stage transform of this slice (a view of the chunk loaded once
            # by the caller); the scatter routine builds the per-atom
            # form-factor tables for it.
            positions_chunk = chunk_pos[s0:s1].astype(np.float32)
            species_chunk = chunk_spc[s0:s1]
            atom_count = int(positions_chunk.shape[0])
            if atom_count == 0:
                return np.zeros((Nz, Ny), dtype=np.complex64)
            positions_chunk = positions_chunk @ stage.rotation.T
            positions_chunk += stage.translation

            # Entrance amplitudes: cached Ein or E0-only sampling.
            if use_depth_ein:
                cache_path = os.path.join(cache_dir, f"ein_chunk_{chunk_id}_{key_hash}.npz")
                with np.load(cache_path) as npz:
                    init_amp = npz["ein"][s0:s1].astype(np.complex64)
            else:
                init_amp = self._ein_bilinear_cpu(
                    pos_np=positions_chunk,
                    tau=tau_zero,
                    phi=phi_zero,
                    E0=E0_np,
                    e1=e1, e2=e2, khat=khat,
                    du=du, dv=dv, uc=uc, vc=vc,
                    s_min=s_min, s_max=s_max
                ).astype(np.complex64)

            out = self.cpu_scatter_chunk_cffi(
                complied_code, ffi_obj, chunk_id, sample, Ny, Nz,
                coords_x_m, coords_y_m, coords_z_m,
                db_dict_f0_all, db_dict_f1f2_all, k_val, stage,
                detector=None, remove_forward_component=remove_forward_component,
                initial_amp_complex=init_amp,
                apply_polarization=apply_polarization,
                apply_spherical_decay=apply_spherical_decay,
                positions_chunk=positions_chunk,
                species_chunk=species_chunk
            )
            return out

        counts = [int(sample.chunk_atom_count(cid)) for cid in range(1, chunk_total + 1)]
        # Small samples still spread over the threads: no slice larger than
        # the sample's share per thread, none smaller than 1000 atoms.
        total = max(1, sum(counts))
        slice_atoms = max(1000, min(slice_atoms, -(-total // max(1, n_threads))))
        n_slices = sum(-(-max(1, n) // slice_atoms) for n in counts)
        self._log("verbose", f"[beam] CPU path: {n_slices} slice(s) of up to {slice_atoms:,} atoms "
                             f"on {min(n_threads, n_slices)} thread(s)")
        final_result = np.zeros((Nz, Ny), dtype=np.complex64)
        # One chunk in host memory at a time; its slices run in parallel and
        # are summed in slice order, so the result does not depend on which
        # thread finished first.
        with ThreadPoolExecutor(max_workers=max(1, min(n_threads, n_slices))) as exe:
            for cid, n_atoms in zip(range(1, chunk_total + 1), counts):
                if n_atoms == 0:
                    continue
                chunk_pos = sample.load_chunk_positions(cid, use_gpu=False)
                chunk_spc = np.asarray(sample.load_chunk_species(cid, use_gpu=False))
                futures = [exe.submit(worker, cid, s0, min(s0 + slice_atoms, n_atoms), chunk_pos, chunk_spc)
                           for s0 in range(0, n_atoms, slice_atoms)]
                for fut in futures:
                    final_result += fut.result()
                del chunk_pos, chunk_spc, futures
        return final_result

    def _ein_for_positions_gpu_fast(
        self,
        pos_g,            # (N,3) float32, Angstrom, on device
        tau_g,            # (NyB,NzB) float32, on device
        phi_g,            # (NyB,NzB) float32, on device
        E0_g,             # (NyB,NzB) complex64, on device
        e1g, e2g, khat_g, # (3,) float32, on device
        s_min, s_max,     # float32, Angstrom
        stream=None
    ):
        """
        Ein for a set of atom positions on the GPU via the fused bilinear kernel.

        Each atom is projected onto beam coordinates (u, v); tau, phi and E0 are
        bilinearly sampled on the beam grid; then
            Ein = E0 * exp(-f * tau) * exp(i * f * phi)
        with f the depth fraction along khat between s_min and s_max.

        Every array must already live on the current device; nothing is copied
        here. Uses self._ein_kernel, compiling it on first use.

        Returns:
            cupy.ndarray: (N,) complex64 Ein per atom, on device.
        """
        if cp is None:
            raise RuntimeError("CuPy is required for _ein_for_positions_gpu_fast")

        kernel = getattr(self, "_ein_kernel", None)
        if kernel is None:
            kernel = self.build_ein_sampler_kernel()
            self._ein_kernel = kernel
        N = int(pos_g.shape[0])
        out = cp.zeros((N,), dtype=cp.complex64)

        threads = 256
        blocks = (N + threads - 1) // threads

        # Reciprocals so the kernel avoids divisions.
        inv_du = cp.float32(1.0 / float(self._beam_du))
        inv_dv = cp.float32(1.0 / float(self._beam_dv))

        NyB = int(self._beam_Ny)
        NzB = int(self._beam_Nz)
        uc = cp.float32(self._beam_uc)
        vc = cp.float32(self._beam_vc)

        # Order must match the kernel signature.
        args = (
            pos_g.astype(cp.float32, copy=False).ravel(),
            np.int32(N),
            tau_g.astype(cp.float32, copy=False).ravel(),
            phi_g.astype(cp.float32, copy=False).ravel(),
            E0_g.view(cp.float32).ravel(),  # pass as float2 underlying storage
            np.int32(NyB),
            np.int32(NzB),
            inv_du,
            inv_dv,
            uc,
            vc,
            e1g.astype(cp.float32, copy=False),
            e2g.astype(cp.float32, copy=False),
            khat_g.astype(cp.float32, copy=False),
            cp.float32(s_min),
            cp.float32(s_max),
            out.ravel()
        )

        kernel((blocks,), (threads,), args, stream=stream)
        return out
    
    @staticmethod
    def _detach_traceback(exc):
        """Drop the tracebacks of exc and its causes so the failed frames, and the device arrays they hold, are freed."""
        seen = set()
        e = exc
        while e is not None and id(e) not in seen:
            seen.add(id(e))
            e.__traceback__ = None
            e = e.__cause__ or e.__context__
        return exc

    @staticmethod
    def _release_device_memory(device_id):
        """Collect garbage, synchronize the device and return CuPy's cached device and pinned memory."""
        gc.collect()
        try:
            with cp.cuda.Device(device_id) as dev:
                try:
                    dev.synchronize()
                except Exception:
                    pass
                cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _run_gpu_workers(self, jobs, label):
        """
        Run jobs = [(device_id, fn, args), ...], one thread each.  A job that
        raises reruns once after its device memory is released (RuntimeWarning);
        a second failure raises RuntimeError.  fn rebuilds its outputs from
        scratch, so a rerun replaces any partial result.
        """
        errors = [None] * len(jobs)

        def run(i):
            _, fn, args = jobs[i]
            try:
                fn(*args)
            except Exception as exc:
                tb = traceback.extract_tb(exc.__traceback__)
                where = f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} in {tb[-1].name}" if tb else "?"
                errors[i] = (self._detach_traceback(exc), where)

        def launch(idx):
            threads = []
            for i in idx:
                errors[i] = None
                t = threading.Thread(target=run, args=(i,))
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            return [i for i in idx if errors[i] is not None]

        failed = launch(range(len(jobs)))
        if failed:
            for i in failed:
                err, where = errors[i]
                warnings.warn(f"[beam] {label}: GPU worker {i} (device {jobs[i][0]}) failed at {where}: "
                              f"{type(err).__name__}: {err}; retrying once", RuntimeWarning)
                self._release_device_memory(jobs[i][0])
            failed = launch(failed)
        if failed:
            for i in failed:
                self._release_device_memory(jobs[i][0])
            i = failed[0]
            err, where = errors[i]
            raise RuntimeError(f"[beam] {label}: GPU worker {i} (device {jobs[i][0]}) failed twice, last at "
                               f"{where}: {type(err).__name__}: {err}") from err

    def interact_beam_gpu(
        self,
        sample,
        measurement_positions,
        measurement_shape,
        stage,
        remove_forward: bool = False,
        use_depth_ein: bool = False,
        ein_cache_dir: str | None = None,
        recompute_cache: bool = False,
        apply_polarization: bool = False,
        spherical_decay: bool = True,
        analyser_mode: str | int = "off",
        analyser_acceptance_angle_rad: float = 0.0,
        analyser_darwin_halfwidth_rad: float = 0.0,
        nominal_phase: bool = False
    ):
        """
        Kinematic scattering on the GPU(s) with an optional analyser. Chunks are
        split across devices and streamed through the scatter kernel; falls back
        to interact_beam_cpu when CuPy or a GPU is missing. analyser_mode is
        "off" | "top_hat" | "darwin" or 0 | 1 | 2 (GPU only). A streaming
        sample generated on the GPU hands its chunks over in device memory.
        A worker that fails is retried once, its chunks from zero at half the
        sub-chunk size after its device memory is freed (RuntimeWarning;
        counted in self.gpu_worker_retries); a second failure raises
        RuntimeError rather than returning the other workers' partial sum.
        With nominal_phase the GPU field is multiplied by
        _nominal_phase_factor once the workers are done; the CPU fallback,
        whose field is already referred to the nominal pixel positions, is
        returned unchanged.
        """
        _analyser_off = (
            analyser_mode is None
            or (isinstance(analyser_mode, str) and analyser_mode.strip().lower() in ("off", "none", "disabled"))
            or (not isinstance(analyser_mode, str) and analyser_mode == 0)
        )
        if cp is None:
            self._log("normal", "[beam] CuPy not installed, falling back to CPU.")
            if not _analyser_off:
                warnings.warn("analyser acceptance is GPU-only; ignored on CPU path")
            return self.interact_beam_cpu(
                sample,
                measurement_positions,
                measurement_shape,
                stage,
                detector=None,
                remove_forward_component=remove_forward,
                use_depth_ein=use_depth_ein,
                ein_cache_dir=ein_cache_dir,
                recompute_cache=recompute_cache,
                apply_polarization=apply_polarization,
                apply_spherical_decay=spherical_decay
            )

        try:
            devices = hardware.gpu_devices()
        except Exception:
            devices = []
        n_gpus = len(devices)
        if n_gpus < 1:
            self._log("normal", "[beam] No GPUs found, falling back to CPU.")
            if not _analyser_off:
                warnings.warn("analyser acceptance is GPU-only; ignored on CPU path")
            return self.interact_beam_cpu(
                sample,
                measurement_positions,
                measurement_shape,
                stage,
                detector=None,
                remove_forward_component=remove_forward,
                use_depth_ein=use_depth_ein,
                ein_cache_dir=ein_cache_dir,
                recompute_cache=recompute_cache,
                apply_polarization=apply_polarization,
                apply_spherical_decay=spherical_decay
            )

        import hashlib
        self._log("normal", f"[beam] Found {n_gpus} GPU(s).")

        class _TmpDet:
            def __init__(self, pix): self.pixel_coordinates = pix
        _det_for_mode = _TmpDet(measurement_positions)

        if not hasattr(self, "_phase_tol_rad"):
            self._phase_tol_rad = 1e-3
        self._select_series_mode_once(sample, _det_for_mode, safety_t_thresh=0.5, verbose=True)

        interaction_kernel = self.build_interaction_kernel(
            series_terms=self._series_terms,
            force_mode=("series" if self._global_use_series else "exact"),
            pixel_phasor=True,
            forward_window=bool(remove_forward)
        )

        db_f0   = self.parse_f0_db_all('f0_WaasKirf.dat')
        db_f1f2 = self.parse_f1f2_db_all('f1f2_CromerLiberman.dat')
        f0_zero = self._build_f0_zero_dict(db_f0)
        self._require_forward_beam()

        Ny, Nz = measurement_shape
        final_result = np.zeros((Nz, Ny), dtype=np.complex64)

        # Detector pixel coordinates (metres) in pinned memory.
        x_coords = self.allocate_pinned_array(measurement_positions[0, :].astype(np.float32) / 1e10)
        y_coords = self.allocate_pinned_array(measurement_positions[1, :].astype(np.float32) / 1e10)
        z_coords = self.allocate_pinned_array(measurement_positions[2, :].astype(np.float32) / 1e10)
        R_pin = self.allocate_pinned_array(stage.rotation)
        T_pin = self.allocate_pinned_array(stage.translation)

        # Detector centre (metres) for the analyser.
        ciy = int(Ny // 2)
        ciz = int(Nz // 2)
        cidx = ciz * Ny + ciy
        centre_x = float(x_coords[cidx]); centre_y = float(y_coords[cidx]); centre_z = float(z_coords[cidx])

        # Analyser mode -> kernel kind code.
        if isinstance(analyser_mode, str):
            m = analyser_mode.strip().lower()
            if m in ("off", "none", "disabled"): analyser_kind = 0
            elif m in ("top_hat", "tophat", "top-hat", "top"): analyser_kind = 1
            elif m in ("darwin", "rolloff", "roll-off"): analyser_kind = 2
            else: analyser_kind = 0
        else:
            analyser_kind = int(analyser_mode)
            if analyser_kind not in (0,1,2): analyser_kind = 0
        apply_analyser = 1 if analyser_kind != 0 else 0

        chunk_total = int(sample.chunk_total or 0)
        self._log("normal", f"[beam] Total of {chunk_total} chunk(s) to process.")
        if chunk_total == 0:
            return np.zeros((Nz, Ny), dtype=np.complex64)

        # The depth window only matters for depth-dependent Ein.  E0-only
        # sampling multiplies it by zero, so the full CPU pass over the sample
        # is skipped then.
        s_min, s_max = (self._compute_global_depth_bounds(sample, stage)
                        if use_depth_ein else (0.0, 1.0))

        # Fill in any missing Ein cache entries.
        key_hash = None
        cache_dir = None
        if use_depth_ein:
            key_hash = self._ein_cache_key(sample, stage, s_min, s_max, 0)
            self._prune_ein_cache(ein_cache_dir or os.path.join(self.directory, "ein_cache"), key_hash)
            cache_dir = ein_cache_dir or os.path.join(self.directory, "ein_cache")
            os.makedirs(cache_dir, exist_ok=True)

            missing = []
            for cid in range(1, chunk_total + 1):
                p = os.path.join(cache_dir, f"ein_chunk_{cid}_{key_hash}.npz")
                if recompute_cache or (not os.path.isfile(p)):
                    missing.append(cid)
            if missing:
                self._log("verbose", f"[beam] Precomputing Ein for {len(missing)} chunk(s).")
                self.precompute_depth_ein_all_chunks(
                    sample, stage,
                    use_gpu=True,
                    ein_cache_dir=cache_dir,
                    recompute_cache=recompute_cache,
                    kernel_radius=0,
                    chunk_ids=missing
                )

        # Split chunks across devices in proportion to their measured speed.
        ranges = hardware.split_ranges(chunk_total, devices)
        partial_results = [None] * n_gpus

        _streams_per_gpu = hardware.scatter_streams_per_gpu(Ny, Nz)

        # The Ein kernel also does E0-only sampling.
        if getattr(self, "_ein_kernel", None) is None:
            self._ein_kernel = self.build_ein_sampler_kernel()

        def gpu_worker(gpu_id, chunk_indices, result_index):
            cp.cuda.Device(devices[gpu_id]).use()

            Rg = cp.asarray(R_pin, dtype=cp.float32)
            Tg = cp.asarray(T_pin, dtype=cp.float32)
            xg = cp.asarray(x_coords); yg = cp.asarray(y_coords); zg = cp.asarray(z_coords)
            # Single forward channel with g = 0: the kernel's M-channel loop
            # collapses to sincos(0) = (0, 1), bit-identical to the
            # single-amplitude path.
            g_vecs_d = cp.zeros(3, dtype=cp.float32)
            _org_dummy_d = cp.zeros(3, dtype=cp.float32)
            # The fast kernel's base phasor: chunks it declines add coherently.
            phz_d = pixel_phasor(xg, yg, zg, float(abs(self._kx_scalar)))

            # Zero tau/phi maps give plain E0 sampling on this device.
            E0_g  = cp.asarray(self._beam_E0_map.astype(np.complex64))
            tau_g = cp.zeros(E0_g.shape, dtype=cp.float32)
            phi_g = cp.zeros_like(tau_g)
            e1g   = cp.asarray(self._beam_e1.astype(np.float32))
            e2g   = cp.asarray(self._beam_e2.astype(np.float32))
            khatg = cp.asarray((self._direction / np.linalg.norm(self._direction)).astype(np.float32))

            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(_streams_per_gpu)]
            dfields = [cp.zeros((Ny * Nz,), dtype=cp.complex64) for _ in streams]

            block = (32, 16)
            grid  = ((Ny + block[0] - 1) // block[0],
                    (Nz + block[1] - 1) // block[1])

            for i, cidx in enumerate(chunk_indices):
                s_id = i % len(streams)
                streams[s_id].synchronize()

                # Species as codes with a label table when the sample stores
                # them that way (one byte per atom); the label array is only
                # built if the general kernel has to run.
                try:
                    spc_codes, spc_labels = sample.load_chunk_species(
                        cidx, use_gpu=False, codes=True)
                    spc_codes = np.asarray(spc_codes)
                    spc_labels = np.asarray(spc_labels, dtype=str)
                    spc = None
                    nA = int(spc_codes.shape[0])
                    present = (spc_labels[np.flatnonzero(np.bincount(spc_codes, minlength=spc_labels.size))]
                               if nA else spc_labels[:0])
                except TypeError:
                    spc_codes, spc_labels = None, None
                    spc = np.asarray(sample.load_chunk_species(cidx, use_gpu=False))
                    nA = int(spc.shape[0])
                    present = pd.unique(spc)
                if nA == 0:
                    continue
                # Species-file identity lets the fast path reuse its species
                # codes across the steps of a scan.
                _spc_file = os.path.join(str(getattr(sample, "directory", "")),
                                         f"atomic_species_{cidx}.npy")
                try:
                    _st = os.stat(_spc_file)
                    species_key = (_spc_file, int(_st.st_mtime_ns), int(_st.st_size), nA)
                except OSError:
                    species_key = None

                _anom_lu = {}                     # element -> f' - i f''
                for el in present:
                    el = str(el)
                    tbl = db_f1f2.get(el) if el in db_f0 else None
                    if tbl is not None:
                        _anom_lu[str(el)] = complex(
                            self.anomalous_term(self._energy, tbl))

                # A file chunk (flush_size atoms, up to 1e8) is handed to the
                # device in host slices the card can hold; one slice on a
                # card with room for the whole chunk.
                host_slice = hardware.scatter_host_slice_atoms(len(streams))
                pos_dev_full = None
                if getattr(sample, "streaming_mode", False) and getattr(sample, "_streaming_use_gpu", False):
                    # A streamed chunk is generated on this device and stays
                    # there; the slices below are views of it.
                    pos_host_full = None
                    pos_dev_full = sample.load_chunk_positions(cidx, use_gpu=True)
                    slices = ([(h0, min(h0 + host_slice, nA)) for h0 in range(0, nA, host_slice)]
                              if host_slice < nA else [(0, nA)])
                elif host_slice < nA:
                    pos_host_full = np.asarray(sample.load_chunk_positions(cidx, use_gpu=False))
                    slices = [(h0, min(h0 + host_slice, nA)) for h0 in range(0, nA, host_slice)]
                else:
                    pos_host_full = None
                    slices = [(0, nA)]
                spc_codes_full, spc_full, nA_full, species_key_full = spc_codes, spc, nA, species_key
                for (h0, h1) in slices:
                  if pos_host_full is not None or pos_dev_full is not None:
                    spc_codes = spc_codes_full[h0:h1] if spc_codes_full is not None else None
                    spc = spc_full[h0:h1] if spc_full is not None else None
                    nA = h1 - h0
                    species_key = (species_key_full + (h0, h1)) if species_key_full is not None else None
                  with streams[s_id]:
                    # Positions to device, then the stage transform.
                    if pos_dev_full is not None:
                        pos = cp.asarray(pos_dev_full[h0:h1], dtype=cp.float32)
                    else:
                        pos = cp.asarray(pos_host_full[h0:h1] if pos_host_full is not None
                                         else sample.load_chunk_positions(cidx, use_gpu=True), dtype=cp.float32)
                    pos = pos @ Rg.T
                    pos += Tg

                    if use_depth_ein:
                        cache_path = os.path.join(cache_dir, f"ein_chunk_{cidx}_{key_hash}.npz")
                        with np.load(cache_path) as npz:
                            arr = npz["ein"][h0:h1]
                        initial_amp = cp.asarray(arr.astype(np.complex64))
                    else:
                        # E0-only sampling (tau=0, phi=0), zero outside beam grid
                        initial_amp = self._ein_for_positions_gpu_fast(
                            pos_g=pos,
                            tau_g=tau_g, phi_g=phi_g, E0_g=E0_g,
                            e1g=e1g, e2g=e2g, khat_g=khatg,
                            s_min=np.float32(s_min), s_max=np.float32(s_max),
                            stream=streams[s_id]
                        )

                    # Try the fast path before any per-atom staging: it carries
                    # its species tables as launch constants, so the host
                    # form-factor fill and per-atom uploads below would be
                    # wasted work.  It also uses per-chunk local origins.
                    pos_m = (pos / 1e10).astype(cp.float32)
                    del pos
                    # Both paths stream the chunk in sub-chunks sized to free
                    # memory: a sample chunk is bounded only by chunk_volume
                    # and can be far too large to hand over whole.  Resident
                    # meanwhile: pos_m plus the incident field, 20 B/atom.
                    sub_n = self._scatter_subchunk_size(1, resident_bytes=20 * nA,
                                                        concurrency=len(streams))
                    if self._fast_scatter(
                            pos_m, initial_amp,
                            spc if spc is not None else (spc_codes, spc_labels),
                            db_f0, f0_zero, _anom_lu, xg, yg, zg,
                            dfields[s_id], Ny, Nz,
                            float(abs(self._kx_scalar)), 1,
                            int(analyser_kind) if apply_analyser else 0,
                            remove_forward, apply_polarization,
                            spherical_decay, float(self._pol_perp_rate), sub_n,
                            species_key=species_key):
                        del pos_m, initial_amp
                        continue

                    # General kernel, staged per sub-chunk, with a single
                    # global origin (use_origins=False).
                    spc_np = np.asarray(spc) if spc is not None else spc_labels[spc_codes]
                    timer_g = hardware.launch_timer("general")
                    c0 = 0
                    while c0 < nA:
                        step = sub_n
                        t_atoms = timer_g.atoms(Ny * Nz, 128)
                        if t_atoms is not None:
                            step = max(128, min(sub_n, t_atoms))
                        c1 = min(c0 + step, nA)
                        try:
                            sub = self._stage_general_subchunk(
                                pos_m[c0:c1], spc_np[c0:c1], initial_amp[c0:c1],
                                False, 128, db_f0, f0_zero, _anom_lu,
                                (self._kx_scalar, self._ky_scalar, self._kz_scalar))
                        except cp.cuda.memory.OutOfMemoryError as exc:
                            # Nothing of this sub-chunk has reached the field
                            # yet: free the pool and retry it smaller.
                            cp.get_default_memory_pool().free_all_blocks()
                            if sub_n <= 128:
                                raise RuntimeError("out of device memory even for one kernel chunk of atoms") from exc
                            sub_n = max(128, ((sub_n // 2) // 128) * 128)
                            self._log("normal", f"[beam] device out of memory; retrying with "
                                                f"{sub_n:,} atoms per launch")
                            continue
                        hardware.timed_launch(
                            "general", float(c1 - c0) * Ny * Nz, interaction_kernel,
                            grid, block,
                            (
                                np.int32(sub["n"]),
                                sub["kx"], sub["ky"], sub["kz"],
                                sub["px"], sub["py"], sub["pz"],
                                sub["amp"],
                                sub["anom"], sub["f0p"], sub["f0z"],
                                xg, yg, zg,
                                dfields[s_id],
                                np.int32(Ny),
                                np.int32(Nz),
                                np.int32(1 if remove_forward else 0),
                                np.int32(1 if apply_polarization else 0),
                                np.int32(1 if spherical_decay else 0),
                                np.float32(self._pol_perp_rate),
                                np.int32(1 if apply_analyser else 0),
                                np.int32(int(analyser_kind)),
                                np.float32(centre_x), np.float32(centre_y), np.float32(centre_z),
                                np.float32(analyser_acceptance_angle_rad),
                                np.float32(analyser_darwin_halfwidth_rad),
                                g_vecs_d,
                                np.int32(0),
                                _org_dummy_d,
                                phz_d,
                            ),
                            stream=streams[s_id]
                        )
                        del sub
                        c0 = c1
                    del pos_m, initial_amp
                pos_dev_full = None

            for st in streams:
                st.synchronize()

            dfield_total = dfields[0]
            for j in range(1, len(dfields)):
                dfield_total += dfields[j]

            partial_results[result_index] = dfield_total.reshape((Nz, Ny)).get()

            del xg, yg, zg, phz_d, E0_g, tau_g, phi_g, e1g, e2g, khatg
            gc.collect()

        # A worker that raises never writes partial_results[gid].  Failures are
        # caught per worker; the failed workers rerun their chunks once from zero
        # (their accumulators restart) at half the sub-chunk size, and a second
        # failure raises instead of returning a partial sum.
        worker_errors = [None] * n_gpus

        def run_worker(gid, cinds):
            try:
                gpu_worker(gid, cinds, gid)
            except Exception as exc:
                tb = traceback.extract_tb(exc.__traceback__)
                where = f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} in {tb[-1].name}" if tb else "?"
                worker_errors[gid] = (self._detach_traceback(exc), where)

        def launch(jobs):
            threads = []
            for gid, cinds in jobs:
                partial_results[gid] = None
                worker_errors[gid] = None
                t = threading.Thread(target=run_worker, args=(gid, cinds))
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            return [(gid, cinds) for gid, cinds in jobs
                    if worker_errors[gid] is not None or partial_results[gid] is None]

        def failure(gid):
            return worker_errors[gid] or (RuntimeError("worker returned no field"), "?")

        failed = launch([(gid, list(range(start_chunk, end_chunk)))
                         for gid, (start_chunk, end_chunk) in enumerate(ranges)])
        if failed:
            for gid, cinds in failed:
                err, where = failure(gid)
                warnings.warn(f"[beam] GPU worker {gid} (device {devices[gid]}) failed at {where}: "
                              f"{type(err).__name__}: {err}; retrying its {len(cinds)} chunk(s) once "
                              f"at half the sub-chunk size", RuntimeWarning)
                self._release_device_memory(devices[gid])
            self.gpu_worker_retries = getattr(self, "gpu_worker_retries", 0) + len(failed)
            prev_override = getattr(self, "_scatter_chunk_override", None)
            self._scatter_chunk_override = max(int(getattr(self, "_kernel_chunk_size", 128)),
                                               self._scatter_subchunk_size(1, concurrency=_streams_per_gpu) // 2)
            try:
                failed = launch(failed)
            finally:
                self._scatter_chunk_override = prev_override
            if failed:
                for gid, _ in failed:
                    self._release_device_memory(devices[gid])
                gid = failed[0][0]
                err, where = failure(gid)
                raise RuntimeError(f"[beam] GPU worker {gid} (device {devices[gid]}) failed twice, last at "
                                   f"{where}: {type(err).__name__}: {err}") from err

        for pr in partial_results:
            if pr is not None:
                final_result += pr
        cp.get_default_memory_pool().free_all_blocks()

        if nominal_phase:
            # Only here, after the GPU workers: the CPU fallbacks above return
            # a field that is already at the nominal positions.
            final_result = (final_result.astype(np.complex128)
                            * self._nominal_phase_factor(measurement_positions, Ny, Nz)).astype(np.complex64)
        return final_result
    
    def _nominal_phase_factor(self, measurement_positions, Ny, Nz):
        """Per-pixel factor exp(i (k |p| - k32 |p32|)), shape (Nz, Ny), complex128.

        ``interact_beam_gpu`` uploads the pixel coordinates as float32 metres
        and the kernels use the float32 wavenumber k32; ``pixel_phasor``
        evaluates exp(i k32 |p32|) in double from those values. A GPU field is
        therefore exact for the rounded pixel p32 and wavenumber k32. This
        factor refers it to the nominal pixel p (double) and k = 2 pi/lambda.
        The atom-dependent remainder, k |p - p32| |x_j| / R0 plus
        (k - k32) |x_j|, is of order 1e-7 k |x_j|: a few 1e-3 rad across a
        micrometre-sized sample.
        """
        P = measurement_positions
        if cp is not None and isinstance(P, cp.ndarray):
            P = P.get()
        P = np.asarray(P)
        p64 = P.astype(np.float64) / 1e10
        # The same expression interact_beam_gpu uploads.
        p32 = np.stack([(P[i, :].astype(np.float32) / 1e10).astype(np.float64) for i in range(3)])
        r64 = np.sqrt(np.sum(p64 * p64, axis=0))
        r32 = np.sqrt(np.sum(p32 * p32, axis=0))
        dr = np.sum((p64 - p32) * (p64 + p32), axis=0) / np.maximum(r64 + r32, 1e-300)   # r64 - r32, stably
        k64 = 2.0 * np.pi / float(self._wavelength)
        k32 = float(np.float32(abs(self._kx_scalar)))
        ph = k64 * dr + (k64 - k32) * r32
        return np.exp(1j * np.mod(ph, 2.0 * np.pi)).reshape(Nz, Ny)

    def atomic_scattering_kinematic(
        self,
        sample,
        detector,
        stage,
        offset=None,
        use_gpu=True,
        remove_forward: bool = False,
        use_depth_ein: bool = False,
        ein_cache_dir: str | None = None,
        recompute_cache: bool = False,
        apply_polarization: bool = False,
        spherical_decay: bool = False,
        analyser_mode: str | int = "off",
        analyser_acceptance_angle_rad: float = 0.0,
        analyser_darwin_halfwidth_rad: float = 0.0,
        nominal_phase: bool = False
    ):
        """
        Single-bounce kinematic scattering on the detector, on GPU or CPU.

        Args:
            sample: Chunked atom positions and species.
            detector: pixel_coordinates (3, Ny*Nz) in Angstrom and shape
                (Ny, Nz), Ny = width, Nz = height.
            stage: rotation (3x3) and translation (3,).
            offset: Subtracted from the final field if given.
            use_gpu: Use the GPU path when CuPy is available.
            remove_forward: Remove the forward scattering that the transmission
                term carries: f(0) W~(Q_perp) in window mode (the default; see
                set_forward_window), or f(0) inside each pixel's cone in cone
                mode, with f(0) including f' and f''. The window removes a band
                Q_perp <~ 1/h (h the beam-grid spacing) that only the
                transmission term puts back, so in window mode a call outside
                atomic_direct_interaction's combined mode logs a warning (the
                result is unchanged).
            use_depth_ein: Use cached per-atom depth-dependent Ein.
            ein_cache_dir: Directory for Ein cache files.
            recompute_cache: Recompute the Ein cache even if present.
            apply_polarization: Apply the polarization factor.
            spherical_decay: Apply 1/R spherical decay.
            analyser_mode: "off"/0, "top_hat"/1, or "darwin"/2. GPU only;
                ignored with a warning on the CPU path.
            analyser_acceptance_angle_rad: Top-hat acceptance angle in radians.
            analyser_darwin_halfwidth_rad: Darwin half-width in radians.
            nominal_phase: Refer the absolute phase of a GPU field to the
                nominal pixel positions and wavenumber (see
                ``_nominal_phase_factor``). The GPU kernels take both in single
                precision, so their field is exact for the rounded values: the
                intensity is unchanged, but each pixel's absolute phase is off by
                up to about 1.2e-7 k R0, from the float32 rounding of k and of
                the pixel coordinates (measured at 17 keV and 1 m: about
                10^3 rad, up to 2.8e3 rad). Set this when the field is added to one
                evaluated at the nominal positions, as
                ``atomic_direct_interaction`` does. The factor is applied only
                when the GPU kernels ran: the CPU path, also when
                interact_beam_gpu falls back to it for lack of a usable device,
                works in double and needs no correction.

        Returns:
            Complex field of shape (Nz, Ny), i.e. (shape[1], shape[0]), with
            offset subtracted if given.
        """
        measurement_positions = detector.pixel_coordinates  # (3, Ny*Nz) in Angstrom
        Ny, Nz = detector.shape

        if remove_forward and not getattr(self, "_with_transmission_term", False):
            win = self.forward_window_params()
            if win is not None:
                # Without the transmission term the window's band is missing.
                q_w = float(np.sqrt(win[4]))
                self._log("normal", f"[beam] warning: remove_forward=True without the transmission term: "
                                    f"the forward window removes f(0) W~(Q_perp) for Q_perp up to "
                                    f"{q_w * 1e-10:.3g} 1/A (about {q_w * float(self._wavelength) / (2 * np.pi) * 1e3:.3g} mrad), "
                                    f"a band the transmission engine carries; without it (atomic_direct_interaction "
                                    f"with transmission=True) that part of the forward scattering is missing "
                                    f"from this field")

        if use_gpu and (cp is not None):
            final_field = self.interact_beam_gpu(
                sample,
                measurement_positions,
                (Ny, Nz),
                stage,
                remove_forward=remove_forward,
                use_depth_ein=use_depth_ein,
                ein_cache_dir=ein_cache_dir,
                recompute_cache=recompute_cache,
                apply_polarization=apply_polarization,
                spherical_decay=spherical_decay,
                analyser_mode=analyser_mode,
                analyser_acceptance_angle_rad=analyser_acceptance_angle_rad,
                analyser_darwin_halfwidth_rad=analyser_darwin_halfwidth_rad,
                nominal_phase=nominal_phase
            )
        else:
            if cp is None and use_gpu:
                self._log("normal", "[beam] Cupy not installed, running CPU mode.")
            # The analyser exists only in the GPU kernels; warn if one was asked for.
            analyser_off = (
                analyser_mode is None
                or (isinstance(analyser_mode, str)
                    and analyser_mode.strip().lower() in ("off", "none", "disabled"))
                or (not isinstance(analyser_mode, str) and analyser_mode == 0)
            )
            if not analyser_off:
                warnings.warn("analyser acceptance is GPU-only; ignored on CPU path")
            final_field = self.interact_beam_cpu(
                sample,
                measurement_positions,
                (Ny, Nz),
                stage,
                detector=None,
                remove_forward_component=remove_forward,
                use_depth_ein=use_depth_ein,
                ein_cache_dir=ein_cache_dir,
                recompute_cache=recompute_cache,
                apply_polarization=apply_polarization,
                apply_spherical_decay=spherical_decay
            )

        return (final_field - offset) if (offset is not None) else final_field
    # -------------------------------------
        
    # -------------------------------------
    # Direct transmission
    def _compute_beam_slice_integrals_cpu(self, sample, stage, slice_edges_A, kernel_radius=0):
        """
        Compute per-slice forward integrals on the beam grid using CPU (Angstrom units).

        For depth slices bounded by slice_edges_A along the beam direction,
        accumulates two slice-wise column integrals on the (NyB, NzB) beam grid:
            - delta_int[k](u,v) = C * sum_atoms_in_slice (f0(0) + f1) * W_TSC
            - beta_int[k](u,v)  = C * sum_atoms_in_slice (f2) * W_TSC

        where C = r_e * lambda^2 / (2*pi * A_pix), W_TSC is the TSC deposition kernel.

        Args:
            sample: Chunked sample object providing chunk_total,
                load_chunk_positions(cid, use_gpu=False) -> (Ni, 3) in Angstrom,
                and load_chunk_species(cid, use_gpu=False) -> (Ni,).
            stage: Rigid transform object with rotation (3x3) and translation (3,)
                arrays applied in Angstrom before deposition.
            slice_edges_A (array_like): Shape (n_slices+1,). Monotonic depth edges
                [s0, ..., sN] in Angstrom along the unit beam direction. Atom with
                depth s goes to slice k where s in [edges[k], edges[k+1]).
            kernel_radius (int, optional): Gaussian blur radius (pixels) applied
                per slice to delta_int/beta_int. Defaults to 0 (disabled).

        Returns:
            tuple: (delta_int_list, beta_int_list) where each is a list of n_slices
                float32 arrays of shape (NyB, NzB) in Angstrom units.

        Note:
            - f0(0) computed from Waasmaier-Kirfel parameters.
            - (f1, f2)(E) from Cromer-Liberman, linearly interpolated at beam energy.
            - Slicing performed along beam direction after stage transform.
            - Uses separable 1D TSC weights in u and v (3x3 stencil).
            - tau_k is clamped >= 0 after optional blurring to prevent unphysical gain.
        """
        # Constants in Angstrom
        r_e_A = 2.81794092e-5
        lam_A = float(self._wavelength) * 1e10
        two_pi = 2.0 * np.pi
        kA = two_pi / lam_A

        du, dv = float(self._beam_du), float(self._beam_dv)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        A_pix_A2 = du * dv

        # Per-slice accumulators of forward sums (real: f0(0)+f1, imag: f2)
        nS = int(len(slice_edges_A) - 1)
        sum_real = [np.zeros((NyB, NzB), np.float32) for _ in range(nS)]
        sum_imag = [np.zeros((NyB, NzB), np.float32) for _ in range(nS)]

        # Databases and forward factors
        f1f2_dict      = self.parse_f1f2_db_all("f1f2_CromerLiberman.dat")
        f0_params_dict = self.parse_f0_db_all('f0_WaasKirf.dat')
        f0_zero_dict   = self._build_f0_zero_dict(f0_params_dict)

        e1 = self._beam_e1.astype(np.float32)
        e2 = self._beam_e2.astype(np.float32)
        k_hat = (self._direction / np.linalg.norm(self._direction)).astype(np.float32)

        def _tsc_w(d):
            w = np.zeros_like(d, dtype=np.float32)
            m0 = d <= 0.5
            w[m0] = 0.75 - d[m0]*d[m0]
            m1 = (~m0) & (d <= 1.5)
            t = 1.5 - d[m1]
            w[m1] = 0.5 * t * t
            return w

        for cid in range(1, int(sample.chunk_total or 0) + 1):
            spc = sample.load_chunk_species(cid, use_gpu=False)
            pos = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32)
            if pos.size == 0:
                continue

            # Stage transform in Angstrom
            pos = pos @ stage.rotation.astype(np.float32).T
            pos += stage.translation.astype(np.float32)

            nA = pos.shape[0]
            f1 = np.zeros(nA, np.float32)
            f2 = np.zeros(nA, np.float32)
            f0z = np.zeros(nA, np.float32)
            for el in np.unique(spc):
                el_s = str(el)
                m = (spc == el_s)
                f0z[m] = float(f0_zero_dict.get(el_s, 0.0))
                tbl = f1f2_dict.get(el_s)
                if tbl is not None:
                    cplx = self.get_f1f2_from_params(self._energy, tbl)
                    f1[m] = float(cplx.real)
                    f2[m] = float(cplx.imag)

            # Beam-basis and slice index
            au = pos[:, 0]*e1[0] + pos[:, 1]*e1[1] + pos[:, 2]*e1[2]
            av = pos[:, 0]*e2[0] + pos[:, 1]*e2[1] + pos[:, 2]*e2[2]
            iu = au/du + float(self._beam_uc)
            iv = av/dv + float(self._beam_vc)

            s_vals = pos[:, 0]*k_hat[0] + pos[:, 1]*k_hat[1] + pos[:, 2]*k_hat[2]
            k_idx = np.clip(np.searchsorted(slice_edges_A, s_vals, side="right") - 1, 0, nS - 1)

            inb = (iu >= 0.0) & (iu <= (NyB - 1)) & (iv >= 0.0) & (iv <= (NzB - 1))
            if not np.any(inb):
                continue

            iu = iu[inb]; iv = iv[inb]
            ki = k_idx[inb]
            fr = (f0z[inb] + f1[inb]).astype(np.float32)
            fi = (f2[inb]).astype(np.float32)

            ic = np.floor(iu + 0.5).astype(np.int64)
            jc = np.floor(iv + 0.5).astype(np.int64)

            du_m1 = np.abs(iu - (ic - 1)); du_0 = np.abs(iu - ic); du_p1 = np.abs(iu - (ic + 1))
            dv_m1 = np.abs(iv - (jc - 1)); dv_0 = np.abs(iv - jc); dv_p1 = np.abs(iv - (jc + 1))

            wu_m1, wu_0, wu_p1 = _tsc_w(du_m1), _tsc_w(du_0), _tsc_w(du_p1)
            wv_m1, wv_0, wv_p1 = _tsc_w(dv_m1), _tsc_w(dv_0), _tsc_w(dv_p1)

            # 3x3 TSC with per-slice accumulation
            for dx, wx in [(-1, wu_m1), (0, wu_0), (1, wu_p1)]:
                ii = ic + dx
                for dy, wy in [(-1, wv_m1), (0, wv_0), (1, wv_p1)]:
                    jj = jc + dy
                    fac = (wx * wy)
                    mask = (ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB) & (fac > 0.0)
                    if not np.any(mask):
                        continue
                    rows = ii[mask]; cols = jj[mask]
                    pidx = (rows * NzB + cols).astype(np.int64)
                    wsel = fac[mask]
                    frs  = fr[mask]
                    fis  = fi[mask]
                    kis  = ki[mask]

                    # group by slice to avoid mixing
                    for s in np.unique(kis):
                        ms = (kis == s)
                        if not np.any(ms):
                            continue
                        np.add.at(sum_real[s].ravel(), pidx[ms], (frs[ms] * wsel[ms]).astype(np.float32))
                        np.add.at(sum_imag[s].ravel(), pidx[ms], (fis[ms] * wsel[ms]).astype(np.float32))

        # sum_real/imag -> per-slice integrals
        C = (r_e_A * (lam_A * lam_A)) / (2.0 * np.pi * A_pix_A2)
        delta_int = [C * sr for sr in sum_real]
        beta_int  = [C * si for si in sum_imag]

        # Optional per-slice blur
        if int(kernel_radius) > 0:
            rad = int(kernel_radius); sig = max(1e-6, rad / 2.0)
            y, x = np.ogrid[-rad:rad+1, -rad:rad+1]
            k = np.exp(-(x*x + y*y) / (2.0 * sig * sig)).astype(np.float32)
            k /= max(k.sum(), 1e-20)
            Fk = _centred_kernel_fft(k, delta_int[0].shape, np)
            for i in range(len(delta_int)):
                d = np.fft.ifft2(np.fft.fft2(delta_int[i]) * Fk).real.astype(np.float32)
                b = np.fft.ifft2(np.fft.fft2(beta_int[i])  * Fk).real.astype(np.float32)
                beta_int[i]  = np.maximum(0.0, b)
                delta_int[i] = d

        return delta_int, beta_int


    def _compute_beam_slice_integrals_gpu(self, sample, stage, slice_edges_A, kernel_radius=0):
        """
        Compute per-slice forward integrals on the beam grid using GPU (Angstrom units).

        Args:
            sample: Chunked sample object (same as CPU version).
            stage: Rigid transform object with rotation and translation (Angstrom).
            slice_edges_A (array_like): Shape (n_slices+1,). Monotonic depth edges
                in Angstrom (same as CPU version).
            kernel_radius (int, optional): Gaussian blur radius in pixels. Defaults to 0.

        Returns:
            tuple: (delta_int_list, beta_int_list) where each is a list of n_slices
                float32 arrays of shape (NyB, NzB). Elements are CuPy arrays on GPU,
                or NumPy arrays if falling back to CPU.

        Note:
            - Falls back to CPU if CuPy is unavailable or no GPU is detected.
            - Atom-wise forward factors assembled on host, then transferred once.
            - Depth binning uses cp.searchsorted on edges (Angstrom).
            - TSC deposition vectorized via cupyx.scatter_add.
            - Optional per-slice Gaussian blur uses cuFFT; tau_k clamped >= 0.
        """
        if (cp is None) or (cp.cuda.runtime.getDeviceCount() < 1):
            return self._compute_beam_slice_integrals_cpu(sample, stage, slice_edges_A, kernel_radius)

        nS = int(len(slice_edges_A) - 1)

        # Constants in Angstrom
        r_e_A = 2.81794092e-5
        lam_A = float(self._wavelength) * 1e10
        A_pix_A2 = float(self._beam_du) * float(self._beam_dv)
        C = (r_e_A * (lam_A * lam_A)) / (2.0 * np.pi * A_pix_A2)

        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        bins = NyB * NzB
        Rg = cp.asarray(stage.rotation, dtype=cp.float32)
        Tg = cp.asarray(stage.translation, dtype=cp.float32)

        e1g = cp.asarray(self._beam_e1, dtype=cp.float32)
        e2g = cp.asarray(self._beam_e2, dtype=cp.float32)
        khatg = cp.asarray((self._direction / np.linalg.norm(self._direction)).astype(np.float32))

        f1f2_dict = self.parse_f1f2_db_all("f1f2_CromerLiberman.dat")
        f0_params = self.parse_f0_db_all('f0_WaasKirf.dat')
        f0_zero   = self._build_f0_zero_dict(f0_params)

        edges_g = cp.asarray(slice_edges_A, dtype=cp.float32)

        def _tsc_w(d):
            w = cp.zeros_like(d, dtype=cp.float32)
            m0 = d <= 0.5
            w[m0] = 0.75 - d[m0]*d[m0]
            m1 = (~m0) & (d <= 1.5)
            t = 1.5 - d[m1]
            w[m1] = 0.5 * t * t
            return w

        # decide window size for accumulator
        # Each window holds W slices; 2 flat arrays of W*bins float32
        accum_bytes_full = int(nS) * bins * 4 * 2
        budget = hardware.slice_accum_budget()  # half the device budget; the rest is atom data + temporaries
        if accum_bytes_full <= budget:
            window_size = nS  # fits in one shot
        else:
            window_size = max(1, budget // (bins * 4 * 2))

        # Host-side accumulator for all slices
        sum_real_host = np.zeros((nS, NyB, NzB), dtype=np.float32)
        sum_imag_host = np.zeros((nS, NyB, NzB), dtype=np.float32)

        # adaptive atom batch cap
        def _atom_batch_cap():
            # Per-atom footprint: pos(12) + fr,fi(8) + projections ~80 bytes + TSC ~120 bytes
            return hardware.slice_atom_batch()

        # Per-chunk host-side scattering factors. The full atom-positions +
        # forward-factor cache for a multi-tens-of-billions-of-atoms sample
        # can easily exceed available host RAM, so the cache is bounded to
        # a fraction of free memory; chunks that don't fit are reloaded on
        # demand inside the slice-window loop below. Total I/O is unchanged
        # whenever the slice loop runs in a single window (the common case).
        def _species_factors(spc_arr):
            nA_local = int(spc_arr.shape[0])
            fr_l = np.zeros(nA_local, np.float32)
            fi_l = np.zeros(nA_local, np.float32)
            for el in np.unique(spc_arr):
                el_s = str(el)
                m = (spc_arr == el_s)
                fr_l[m] = float(f0_zero.get(el_s, 0.0))
                tbl = f1f2_dict.get(el_s)
                if tbl is not None:
                    cplx = self.get_f1f2_from_params(self._energy, tbl)
                    fr_l[m] += float(cplx.real)
                    fi_l[m]  = float(cplx.imag)
            return fr_l, fi_l

        cache_budget = hardware.slice_cache_bytes()

        total_chunks = int(sample.chunk_total or 0)
        chunk_cache = {}      # cid -> (pos, fr_h, fi_h)
        empty_chunks = set()
        cached_bytes = 0
        for cid in range(1, total_chunks + 1):
            spc = sample.load_chunk_species(cid, use_gpu=False)
            pos = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32, copy=False)
            nA = pos.shape[0]
            if nA == 0:
                empty_chunks.add(cid)
                continue
            bytes_here = int(pos.nbytes) + nA * 8  # pos + fr_h(4) + fi_h(4)
            if cached_bytes + bytes_here > cache_budget:
                # Cache budget reached; release this chunk and stop caching.
                # Remaining chunks are loaded on demand below.
                del pos, spc
                break
            fr_h, fi_h = _species_factors(spc)
            chunk_cache[cid] = (pos, fr_h, fi_h)
            cached_bytes += bytes_here
        n_cached = len(chunk_cache)
        n_uncached = total_chunks - n_cached - len(empty_chunks)
        self._log("normal",
                  f"[beam] chunk cache: {n_cached}/{total_chunks} chunks cached "
                  f"({cached_bytes/1024**3:.2f} GB), "
                  f"{n_uncached} streamed from disk per slice window.")

        from concurrent.futures import ThreadPoolExecutor
        prefetch_window = 2
        prefetch_pool = ThreadPoolExecutor(max_workers=prefetch_window)
        stream_h2d = cp.cuda.Stream(non_blocking=True)

        def _prefetch_chunk(cid):
            """
            Worker-thread task: returns (cid, gpu_data_or_None).

            For cached chunks this just transfers the already-host data H2D.
            For streamed (uncached) chunks it loads from disk, computes
            forward factors, pins the host arrays, and copies them to GPU
            on the dedicated H2D stream. The worker thread synchronizes on
            that stream before returning so callers receive ready-to-use
            GPU arrays.
            """
            if cid in empty_chunks:
                return cid, None
            if cid in chunk_cache:
                pos_h, fr_h, fi_h = chunk_cache[cid]
                pin_required = False
            else:
                spc_l = sample.load_chunk_species(cid, use_gpu=False)
                pos_l = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32, copy=False)
                if pos_l.shape[0] == 0:
                    empty_chunks.add(cid)
                    return cid, None
                fr_l, fi_l = _species_factors(spc_l)
                # Pin streamed chunks so the H2D copy on stream_h2d is truly
                # asynchronous with the main thread's compute kernels.
                try:
                    pos_h = self.allocate_pinned_array(pos_l, dtype=np.float32)
                    fr_h  = self.allocate_pinned_array(fr_l,  dtype=np.float32)
                    fi_h  = self.allocate_pinned_array(fi_l,  dtype=np.float32)
                except Exception:
                    # Pinning can fail if pinned memory is exhausted; fall
                    # back to pageable arrays. H2D will still happen, just
                    # synchronously inside cp.asarray.
                    pos_h, fr_h, fi_h = pos_l, fr_l, fi_l
                pin_required = True
            with stream_h2d:
                pos_g = cp.asarray(pos_h)
                fr_g  = cp.asarray(fr_h)
                fi_g  = cp.asarray(fi_h)
            # Synchronize on the worker thread, not main, so the main thread
            # keeps issuing compute kernels on its stream while this chunk's
            # transfers land on the device.
            stream_h2d.synchronize()
            # Drop pinned host buffers now that data is on GPU; for cached
            # chunks the canonical reference lives in chunk_cache.
            if pin_required:
                del pos_h, fr_h, fi_h
            return cid, (pos_g, fr_g, fi_g)

        try:
            # Process slices in windows
            for w_start in range(0, nS, window_size):
                w_end = min(w_start + window_size, nS)
                w_len = w_end - w_start
                w_bins = w_len * bins

                sum_real_flat = cp.zeros(w_bins, dtype=cp.float32)
                sum_imag_flat = cp.zeros(w_bins, dtype=cp.float32)

                # Prime the pipeline with prefetch_window chunks ahead.
                inflight = {}
                for cid_init in range(1, min(prefetch_window, total_chunks) + 1):
                    inflight[cid_init] = prefetch_pool.submit(_prefetch_chunk, cid_init)
                next_cid = prefetch_window + 1

                for cid in range(1, total_chunks + 1):
                    # Block until this chunk is on the GPU.
                    fut = inflight.pop(cid, None)
                    if fut is None:
                        # Late submission (in case prefetch_window > total)
                        fut = prefetch_pool.submit(_prefetch_chunk, cid)
                    _, gpu_data = fut.result()

                    # Submit the next prefetch immediately so the pool is
                    # always working on chunks ahead of compute.
                    if next_cid <= total_chunks:
                        inflight[next_cid] = prefetch_pool.submit(_prefetch_chunk, next_cid)
                        next_cid += 1

                    if gpu_data is None:
                        continue
                    pos_g, fr_g, fi_g = gpu_data
                    nA = int(pos_g.shape[0])

                    batch_cap = _atom_batch_cap()

                    for b_start in range(0, nA, batch_cap):
                        b_end = min(b_start + batch_cap, nA)

                        # GPU views (no copy) into the prefetched arrays.
                        pos_b = pos_g[b_start:b_end]
                        fr = fr_g[b_start:b_end]
                        fi = fi_g[b_start:b_end]

                        posg = pos_b @ Rg.T
                        posg = posg + Tg

                        au = posg[:, 0]*e1g[0] + posg[:, 1]*e1g[1] + posg[:, 2]*e1g[2]
                        av = posg[:, 0]*e2g[0] + posg[:, 1]*e2g[1] + posg[:, 2]*e2g[2]
                        iu = au/float(self._beam_du) + float(self._beam_uc)
                        iv = av/float(self._beam_dv) + float(self._beam_vc)

                        s_vals = posg[:, 0]*khatg[0] + posg[:, 1]*khatg[1] + posg[:, 2]*khatg[2]
                        ki = cp.clip(cp.searchsorted(edges_g, s_vals, side="right") - 1, 0, nS - 1)

                        # Filter to atoms inside the beam grid and the
                        # current slice window.  An empty-mask scatter_add is
                        # a cheap GPU no-op, so there is no bool(inb.any())
                        # test here; it would force a host sync per batch.
                        inb = ((iu >= 0.0) & (iu <= (NyB - 1)) &
                               (iv >= 0.0) & (iv <= (NzB - 1)) &
                               (ki >= w_start) & (ki < w_end))

                        iu = iu[inb]; iv = iv[inb]
                        fr_b = fr[inb]; fi_b = fi[inb]
                        ki_b = (ki[inb] - w_start).astype(cp.int64)

                        ic = cp.floor(iu + 0.5).astype(cp.int64)
                        jc = cp.floor(iv + 0.5).astype(cp.int64)

                        du_m1 = cp.abs(iu - (ic - 1)); du_0 = cp.abs(iu - ic); du_p1 = cp.abs(iu - (ic + 1))
                        dv_m1 = cp.abs(iv - (jc - 1)); dv_0 = cp.abs(iv - jc); dv_p1 = cp.abs(iv - (jc + 1))

                        wu_m1, wu_0, wu_p1 = _tsc_w(du_m1), _tsc_w(du_0), _tsc_w(du_p1)
                        wv_m1, wv_0, wv_p1 = _tsc_w(dv_m1), _tsc_w(dv_0), _tsc_w(dv_p1)

                        # fused scatter_add over (slice, pixel)
                        for dx, wx in [(-1, wu_m1), (0, wu_0), (1, wu_p1)]:
                            ii = ic + dx
                            for dy, wy in [(-1, wv_m1), (0, wv_0), (1, wv_p1)]:
                                jj = jc + dy
                                fac = wx * wy
                                mask = (ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB) & (fac > 0.0)
                                if not bool(mask.any()):
                                    continue
                                pidx = (ii[mask] * NzB + jj[mask]).astype(cp.int64)
                                flat_idx = (ki_b[mask] * bins + pidx)
                                wsel = fac[mask]
                                cupyx.scatter_add(sum_real_flat, flat_idx, (fr_b[mask] * wsel).astype(cp.float32))
                                cupyx.scatter_add(sum_imag_flat, flat_idx, (fi_b[mask] * wsel).astype(cp.float32))

                    del pos_g, fr_g, fi_g, gpu_data

                # Copy window results to host
                sum_real_host[w_start:w_end] = sum_real_flat.reshape(w_len, NyB, NzB).get()
                sum_imag_host[w_start:w_end] = sum_imag_flat.reshape(w_len, NyB, NzB).get()
                del sum_real_flat, sum_imag_flat
        finally:
            prefetch_pool.shutdown(wait=True)

        # Convert sums to per-slice integrals (keep on host as numpy)
        delta_int = [np.float32(C) * sum_real_host[s] for s in range(nS)]
        beta_int  = [np.float32(C) * sum_imag_host[s] for s in range(nS)]

        # Optional blur per slice (transiently on GPU, one at a time)
        if int(kernel_radius) > 0 and len(delta_int) > 0:
            rad = int(kernel_radius); sig = max(1e-6, rad / 2.0)
            yg = cp.arange(-rad, rad + 1, dtype=cp.float32)[:, None]
            xg = cp.arange(-rad, rad + 1, dtype=cp.float32)[None, :]
            kg = cp.exp(-(xg * xg + yg * yg) / (2.0 * sig * sig))
            kg /= cp.sum(kg)
            Fk = _centred_kernel_fft(kg, delta_int[0].shape, cp)
            for i in range(len(delta_int)):
                d_g = cp.asarray(delta_int[i])
                b_g = cp.asarray(beta_int[i])
                d_g = cp.fft.ifft2(cp.fft.fft2(d_g) * Fk).real.astype(cp.float32)
                b_g = cp.fft.ifft2(cp.fft.fft2(b_g) * Fk).real.astype(cp.float32)
                b_g = cp.maximum(cp.float32(0.0), b_g)
                delta_int[i] = d_g.get()
                beta_int[i]  = b_g.get()
            del d_g, b_g
            cp.get_default_memory_pool().free_all_blocks()

        return delta_int, beta_int
    
    def _auto_slice_count_linear_regime(
        self,
        sample,
        stage,
        kernel_radius=0,
        target_step=0.1,
        use_gpu=True,
        max_slices=2048,
        n_init=None,
        absorption_multiplier=1.0,
    ):
        """
        Choose the number of projection slices so each slice stays in the linear regime.

        Ensures every thin-slice update A_k(u,v) = exp(-tau_k + i*phi_k) satisfies
        max(|phi_k(u,v)|, tau_k(u,v)) <= target_step across all slices and pixels.

        Args:
            sample: Chunked sample object. Stage transform is applied (Angstrom).
            stage: Rigid transform object with rotation and translation arrays.
            kernel_radius (int, optional): Gaussian blur radius (pixels) forwarded
                to the per-slice integrals. Defaults to 0.
            target_step (float, optional): Maximum allowed per-slice change
                (radians or unitless attenuation). Defaults to 0.1.
            use_gpu (bool, optional): If True and CuPy is available, use GPU path
                for A(u,v) and per-slice integrals. Defaults to True.
            max_slices (int, optional): Hard cap on slice count to avoid runaway
                refinement. Defaults to 2048.
            n_init (int or None, optional): If provided, start refinement from this
                value instead of the computed lower bound n0.
            absorption_multiplier (float, optional): Multiplicative factor for
                absorption coefficient. Applied when checking tau bounds.
                Defaults to 1.0.

        Returns:
            tuple: (n_final, edges_A, delta_list, beta_list, info) where:
                - n_final (int): Chosen number of slices (>= 1).
                - edges_A (np.ndarray): Shape (n_final+1,), depth edges in Angstrom.
                - delta_list (list): Per-slice delta integrals (CuPy or NumPy arrays).
                - beta_list (list): Per-slice beta integrals (CuPy or NumPy arrays).
                - info (dict): Diagnostics with keys 'phi_max', 'tau_max', 'n0'.

        Note:
            - Thickness is measured along the unit beam direction after stage transform.
            - If thickness <= 0, returns a single empty slice with zeros.
            - Refinement uses equal-depth bins, which are monotone in n.
            - No global state is modified; the caller decides what to do with
              the returned data.
        """
        use_gpu = bool(use_gpu and (cp is not None))

        # Depth window and trivial thickness guard
        s_min_A, s_max_A = self._compute_global_depth_bounds(sample, stage)
        thickness_A = float(max(0.0, s_max_A - s_min_A))
        if thickness_A <= 0.0:
            return 1, np.array([s_min_A, s_max_A], dtype=np.float32), [], [], {"phi_max": 0.0, "tau_max": 0.0, "n0": 1}

        two_pi = 2.0 * np.pi
        lam_A = float(self._wavelength) * 1e10
        kA = two_pi / lam_A
        ts = float(max(1e-6, target_step))

        # Quick lower bound from the full-thickness A(u,v)
        if use_gpu:
            A_full = self._compute_beam_column_A_map_gpu(sample, stage, kernel_radius)
            Ab = cp.asarray(A_full)
            phi_tot_max = float(cp.max(cp.abs(cp.angle(Ab))).get())
            tau_tot_max = float(cp.max(cp.maximum(-cp.log(cp.abs(Ab) + cp.float32(1e-20)), cp.float32(0.0))).get())
        else:
            A_full = self._compute_beam_column_A_map_cpu(sample, stage, kernel_radius)
            Ab = np.asarray(A_full)
            phi_tot_max = float(np.max(np.abs(np.angle(Ab))))
            tau_tot_max = float(np.max(np.maximum(-np.log(np.abs(Ab) + np.float32(1e-20)), 0.0)))

        abs_m = float(absorption_multiplier)
        n0 = int(max(1, np.ceil(max(phi_tot_max, abs_m * tau_tot_max) / ts)))
        n_start = int(max(1, n_init if (n_init is not None) else n0))
        n_start = min(n_start, int(max_slices))

        # Round up to the next power of 2 so every coarser trial divides evenly
        n_fine = n_start
        p = 1
        while p < n_fine:
            p *= 2
        n_fine = min(p, int(max_slices))

        # Slice integrals are computed once, at the finest resolution
        edges_fine = np.linspace(s_min_A, s_max_A, n_fine + 1, dtype=np.float32)
        if use_gpu:
            delta_fine, beta_fine = self._compute_beam_slice_integrals_gpu(
                sample, stage, edges_fine, kernel_radius)
        else:
            delta_fine, beta_fine = self._compute_beam_slice_integrals_cpu(
                sample, stage, edges_fine, kernel_radius)

        # Helper: check max per-slice phase/attenuation for a given n
        # by merging groups of (n_fine // n) consecutive fine slices.
        # Slice integrals are numpy arrays (host-side) so use numpy ops.
        def _check_n(n_trial):
            if n_trial == n_fine:
                d_list, b_list = delta_fine, beta_fine
            else:
                group = n_fine // n_trial
                d_list, b_list = [], []
                for i in range(n_trial):
                    s = i * group
                    d_merged = delta_fine[s].copy()
                    b_merged = beta_fine[s].copy()
                    for j in range(1, group):
                        d_merged += delta_fine[s + j]
                        b_merged += beta_fine[s + j]
                    d_list.append(d_merged)
                    b_list.append(b_merged)

            phi_max = 0.0
            tau_max = 0.0
            for d, b in zip(d_list, b_list):
                pm = float(np.max(np.abs((-kA) * d)))
                tm = float(np.max(np.maximum(kA * abs_m * b, 0.0)))
                if pm > phi_max: phi_max = pm
                if tm > tau_max: tau_max = tm

            return phi_max, tau_max, d_list, b_list

        # Search from coarsest (n_start) upward by doubling until target is met
        n = n_start
        while True:
            # Only trial values that evenly divide n_fine
            n_trial = min(n, n_fine)
            while n_fine % n_trial != 0 and n_trial < n_fine:
                n_trial += 1
            n_trial = min(n_trial, n_fine)

            phi_max, tau_max, d_list, b_list = _check_n(n_trial)

            if max(phi_max, tau_max) <= ts or n_trial >= int(max_slices):
                edges_out = np.linspace(s_min_A, s_max_A, n_trial + 1, dtype=np.float32)
                info = {"phi_max": float(phi_max), "tau_max": float(tau_max), "n0": int(n0)}
                return int(max(1, n_trial)), edges_out, d_list, b_list, info

            if n_trial >= n_fine:
                # Already at finest resolution computed; return it
                edges_out = np.linspace(s_min_A, s_max_A, n_fine + 1, dtype=np.float32)
                info = {"phi_max": float(phi_max), "tau_max": float(tau_max), "n0": int(n0)}
                return int(max(1, n_fine)), edges_out, delta_fine, beta_fine, info

            n = min(n * 2, int(max_slices))

    def _compute_beam_column_A_map_cpu(self, sample, stage, kernel_radius=0):
        """
        Build the transmission column map A(u,v) = exp(-tau + i*phi) on the beam grid using CPU.

        For each atom in each chunk, the algorithm projects its position into beam-basis
        grid coordinates (u,v), accumulates real (tau) and imaginary (phi) parts on nearby
        pixels using a compact kernel (nearest grid point or higher-order, as implemented),
        and finally exponentiates to form A.

        Args:
            sample: Chunked sample object; must provide:
                - chunk_total (int)
                - load_chunk_positions(cid, use_gpu=False) -> (Ni, 3) Angstrom
                - load_chunk_species(cid, use_gpu=False) -> (Ni,)
            stage: Object providing rotation (3x3) and translation (3,) for sample-to-beam frame.
            kernel_radius (int): Optional Gaussian blur radius (pixels) applied to tau and phi
                after accumulation; set 0 to disable.

        Returns:
            numpy.ndarray: Complex64 array of shape (NyB, NzB) with A(u,v) on the beam grid.

        Notes:
            - Only atoms whose projected indices fall inside the beam grid contribute.
            - tau is lower-bounded at 0 after blur to avoid unphysical gain.
            - Units: positions and spacings are in Angstrom.
        """
        # Constants (angstrom)
        r_e_A = 2.81794092e-5
        lam_A = self._wavelength * 1e10

        # Beam-grid geometry
        du, dv = float(self._beam_du), float(self._beam_dv)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        A_pix_A2 = du * dv

        # Accumulate column sums of forward factors (real and imag parts)
        sum_real = np.zeros((NyB, NzB), np.float32)  # sum of f0(0)+f1
        sum_imag = np.zeros((NyB, NzB), np.float32)  # sum of f2

        # Databases
        f1f2_dict      = self.parse_f1f2_db_all("f1f2_CromerLiberman.dat")
        f0_params_dict = self.parse_f0_db_all('f0_WaasKirf.dat')
        f0_zero_dict   = self._build_f0_zero_dict(f0_params_dict)

        e1 = self._beam_e1
        e2 = self._beam_e2

        def _tsc_w(d):
            # 1D TSC weights for distances in pixel units (centered on integer indices)
            w = np.zeros_like(d, dtype=np.float32)
            m0 = d <= 0.5
            w[m0] = 0.75 - d[m0]*d[m0]
            m1 = (~m0) & (d <= 1.5)
            t = 1.5 - d[m1]
            w[m1] = 0.5 * t * t
            return w

        for cid in range(1, sample.chunk_total + 1):
            spc = sample.load_chunk_species(cid, use_gpu=False)
            pos = sample.load_chunk_positions(cid, use_gpu=False).astype(np.float32)  # Angstrom
            if pos.size == 0:
                continue

            # Stage transform in real space (angstrom)
            pos = pos @ stage.rotation.T
            pos += stage.translation

            nA = pos.shape[0]
            f1  = np.zeros(nA, np.float32)
            f2  = np.zeros(nA, np.float32)
            f0z = np.zeros(nA, np.float32)
            for el in np.unique(spc):
                el_s = str(el)
                m = (spc == el_s)
                f0z[m] = float(f0_zero_dict.get(el_s, 0.0))
                tbl = f1f2_dict.get(el_s)
                if tbl is not None:
                    cplx = self.get_f1f2_from_params(self._energy, tbl)
                    f1[m] = float(cplx.real)
                    f2[m] = float(cplx.imag)

            # Project to beam basis and grid indices
            au = pos[:, 0]*e1[0] + pos[:, 1]*e1[1] + pos[:, 2]*e1[2]
            av = pos[:, 0]*e2[0] + pos[:, 1]*e2[1] + pos[:, 2]*e2[2]
            iu = au/du + self._beam_uc
            iv = av/dv + self._beam_vc

            inb = (iu >= 0.0) & (iu <= (NyB - 1)) & (iv >= 0.0) & (iv <= (NzB - 1))
            if not np.any(inb):
                continue

            iu = iu[inb]; iv = iv[inb]
            fr = (f0z[inb] + f1[inb]).astype(np.float32)  # real forward factor
            fi = (f2[inb]).astype(np.float32)             # imag forward factor

            ic = np.floor(iu + 0.5).astype(np.int64)
            jc = np.floor(iv + 0.5).astype(np.int64)

            du_m1 = np.abs(iu - (ic - 1)); du_0 = np.abs(iu - ic); du_p1 = np.abs(iu - (ic + 1))
            dv_m1 = np.abs(iv - (jc - 1)); dv_0 = np.abs(iv - jc); dv_p1 = np.abs(iv - (jc + 1))

            wu_m1, wu_0, wu_p1 = _tsc_w(du_m1), _tsc_w(du_0), _tsc_w(du_p1)
            wv_m1, wv_0, wv_p1 = _tsc_w(dv_m1), _tsc_w(dv_0), _tsc_w(dv_p1)

            idx_list_R = []; w_list_R = []
            idx_list_I = []; w_list_I = []

            def _push(ii, jj, fac, val):
                mask = (ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB) & (fac > 0.0)
                if not np.any(mask):
                    return
                rows = ii[mask]; cols = jj[mask]
                idx  = (rows * NzB + cols).astype(np.int64)
                w    = (val[mask] * fac[mask]).astype(np.float32)
                return idx, w

            # 3x3 TSC deposition for both real and imaginary forward sums
            for dx, wx in [(-1, wu_m1), (0, wu_0), (1, wu_p1)]:
                ii = ic + dx
                for dy, wy in [( -1, wv_m1), (0, wv_0), (1, wv_p1)]:
                    jj   = jc + dy
                    fac  = wx * wy

                    r = _push(ii, jj, fac, fr)
                    if r is not None:
                        idx_list_R.append(r[0]); w_list_R.append(r[1])
                    r = _push(ii, jj, fac, fi)
                    if r is not None:
                        idx_list_I.append(r[0]); w_list_I.append(r[1])

            if idx_list_R:
                idxR = np.concatenate(idx_list_R); wR = np.concatenate(w_list_R)
                idxI = np.concatenate(idx_list_I); wI = np.concatenate(w_list_I)
                np.add.at(sum_real.ravel(), idxR, wR)
                np.add.at(sum_imag.ravel(), idxI, wI)

        # Convert forward sums -> total phase/attenuation (column integrals)
        # phi = -k*delta_int, tau = k*beta_int, with:
        # delta_int = (r_e * lambda^2 / (2*pi) / A_pix) * sum_real
        # beta_int  = (r_e * lambda^2 / (2*pi) / A_pix) * sum_imag
        two_pi = 2.0 * np.pi
        C = (r_e_A * (lam_A * lam_A)) / (two_pi * A_pix_A2)  # dimensionless
        delta_int = C * sum_real.astype(np.float32)
        beta_int  = C * sum_imag.astype(np.float32)

        kA = two_pi / lam_A
        phi = (-kA * delta_int).astype(np.float32)
        tau = ( kA * beta_int ).astype(np.float32)

        # Numerical safety: never allow gain
        tau = np.maximum(tau, np.float32(0.0))

        # Optional blur (same as before)
        if kernel_radius > 0:
            rad = int(kernel_radius); sig = rad / 2.0
            y, x = np.ogrid[-rad:rad+1, -rad:rad+1]
            k = np.exp(-(x*x + y*y) / (2.0*sig*sig)).astype(np.float32)
            k /= k.sum()
            Fk = _centred_kernel_fft(k, phi.shape, np)
            phi = np.fft.ifft2(np.fft.fft2(phi) * Fk).real.astype(np.float32)
            tau = np.fft.ifft2(np.fft.fft2(tau) * Fk).real.astype(np.float32)
            tau = np.maximum(tau, np.float32(0.0))  # keep no-gain after blur

        A_map = np.exp(-tau + 1j * phi).astype(np.complex64)
        return A_map

    def _compute_beam_column_A_map_gpu(self, sample, stage, kernel_radius=0):
        """
        Compute A(u,v) = exp(-tau + i*phi) on the beam grid (GPU).

        Only atoms with (iu,iv) inside the beam grid contribute.
        """
        if cp is None:
            return self._compute_beam_column_A_map_cpu(sample, stage, kernel_radius)

        n_gpus = cp.cuda.runtime.getDeviceCount()
        if n_gpus < 1:
            return self._compute_beam_column_A_map_cpu(sample, stage, kernel_radius)

        # Constants (angstrom)
        r_e_A = 2.81794092e-5
        lam_A = self._wavelength * 1e10

        du, dv = float(self._beam_du), float(self._beam_dv)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        A_pix_A2 = du * dv

        # Pin stage for faster H2D
        R_pin = self.allocate_pinned_array(stage.rotation)
        T_pin = self.allocate_pinned_array(stage.translation)

        # Databases
        f1f2_dict      = self.parse_f1f2_db_all("f1f2_CromerLiberman.dat")
        f0_params_dict = self.parse_f0_db_all('f0_WaasKirf.dat')
        f0_zero_dict   = self._build_f0_zero_dict(f0_params_dict)

        partial = [None] * n_gpus
        chunks_per_gpu = sample.chunk_total // n_gpus
        remainder      = sample.chunk_total % n_gpus

        def worker(dev_id, chunks, out_idx):
            cp.cuda.Device(dev_id).use()
            Rg = cp.asarray(R_pin); Tg = cp.asarray(T_pin)
            batch = int(max(32768, hardware.slice_atom_batch(dev_id) * 220 // 600))

            sum_real_g = cp.zeros((NyB, NzB), dtype=cp.float32)
            sum_imag_g = cp.zeros((NyB, NzB), dtype=cp.float32)

            def _tsc_w(d):
                w = cp.zeros_like(d, dtype=cp.float32)
                m0 = d <= 0.5
                w[m0] = 0.75 - d[m0] * d[m0]
                m1 = (~m0) & (d <= 1.5)
                t = 1.5 - d[m1]
                w[m1] = 0.5 * t * t
                return w

            for cid in chunks:
                spc = sample.load_chunk_species(cid, use_gpu=False)
                pos = sample.load_chunk_positions(cid, use_gpu=False)  # Angstrom
                nA  = pos.shape[0]
                if nA == 0:
                    continue

                # Build per-atom forward factors on host
                f1  = np.zeros(nA, np.float32)
                f2  = np.zeros(nA, np.float32)
                f0z = np.zeros(nA, np.float32)
                for el in pd.unique(spc):
                    el_s = str(el)
                    m = (spc == el_s)
                    f0z[m] = float(f0_zero_dict.get(el_s, 0.0))
                    tbl = f1f2_dict.get(el_s)
                    if tbl is not None:
                        cplx = self.get_f1f2_from_params(self._energy, tbl)
                        f1[m] = float(cplx.real)
                        f2[m] = float(cplx.imag)

                # Batches bound the device footprint (about 600 B per atom here:
                # projections, TSC weights and the 9-neighbour index/weight lists),
                # as in the slice path. A chunk within one batch is processed exactly
                # as before; larger chunks (e.g. 5e7-atom disk chunks) no longer
                # need the whole chunk's lists on the device at once.
                fr_h = f0z + f1
                for b0 in range(0, nA, batch):
                    b1 = min(b0 + batch, nA)
                    fr_g = cp.asarray(fr_h[b0:b1], dtype=cp.float32)  # real forward part
                    fi_g = cp.asarray(f2[b0:b1],   dtype=cp.float32)  # imag forward part

                    posg = cp.asarray(pos[b0:b1], dtype=cp.float32)
                    posg = posg @ Rg.T; posg += Tg

                    e1g = cp.asarray(self._beam_e1)
                    e2g = cp.asarray(self._beam_e2)
                    au = posg[:, 0]*e1g[0] + posg[:, 1]*e1g[1] + posg[:, 2]*e1g[2]
                    av = posg[:, 0]*e2g[0] + posg[:, 1]*e2g[1] + posg[:, 2]*e2g[2]

                    iu = au/du + self._beam_uc
                    iv = av/dv + self._beam_vc

                    inb = (iu >= 0.0) & (iu <= (NyB - 1)) & (iv >= 0.0) & (iv <= (NzB - 1))
                    if not bool(cp.any(inb)):
                        continue

                    iu = iu[inb]; iv = iv[inb]
                    fr = fr_g[inb]; fi = fi_g[inb]

                    ic = cp.floor(iu + 0.5).astype(cp.int64)
                    jc = cp.floor(iv + 0.5).astype(cp.int64)

                    du_m1 = cp.abs(iu - (ic - 1)); du_0 = cp.abs(iu - ic); du_p1 = cp.abs(iu - (ic + 1))
                    dv_m1 = cp.abs(iv - (jc - 1)); dv_0 = cp.abs(iv - jc); dv_p1 = cp.abs(iv - (jc + 1))

                    wu_m1, wu_0, wu_p1 = _tsc_w(du_m1), _tsc_w(du_0), _tsc_w(du_p1)
                    wv_m1, wv_0, wv_p1 = _tsc_w(dv_m1), _tsc_w(dv_0), _tsc_w(dv_p1)

                    idxR = []; wR = []
                    idxI = []; wI = []

                    def _push(ii, jj, fac, val):
                        mask = (ii >= 0) & (ii < NyB) & (jj >= 0) & (jj < NzB) & (fac > 0.0)
                        if not bool(cp.any(mask)):
                            return None
                        rows = ii[mask]; cols = jj[mask]
                        idx  = (rows * NzB + cols).astype(cp.int64)
                        w    = (val[mask] * fac[mask]).astype(cp.float32)
                        return idx, w

                    for dx, wx in [(-1, wu_m1), (0, wu_0), (1, wu_p1)]:
                        ii = ic + dx
                        for dy, wy in [(-1, wv_m1), (0, wv_0), (1, wv_p1)]:
                            jj = jc + dy
                            fac = wx * wy
                            r = _push(ii, jj, fac, fr)
                            if r is not None:
                                idxR.append(r[0]); wR.append(r[1])
                            r = _push(ii, jj, fac, fi)
                            if r is not None:
                                idxI.append(r[0]); wI.append(r[1])

                    if idxR:
                        idxR = cp.concatenate(idxR); wR = cp.concatenate(wR)
                        idxI = cp.concatenate(idxI); wI = cp.concatenate(wI)
                        bins = NyB * NzB
                        sum_real_g += self._safe_bincount_gpu(idxR, wR, bins, dtype=cp.float32).reshape(NyB, NzB)
                        sum_imag_g += self._safe_bincount_gpu(idxI, wI, bins, dtype=cp.float32).reshape(NyB, NzB)

                cp.get_default_memory_pool().free_all_blocks()

            # Convert forward sums -> phi, tau
            two_pi = 2.0 * np.pi
            C = (r_e_A * (lam_A * lam_A)) / (two_pi * A_pix_A2)
            delta_int = C * sum_real_g
            beta_int  = C * sum_imag_g

            kA = two_pi / lam_A
            phi_g = (-kA * delta_int).astype(cp.float32)
            tau_g = ( kA * beta_int ).astype(cp.float32)
            tau_g = cp.maximum(tau_g, cp.float32(0.0))  # no gain

            if kernel_radius > 0:
                rad = int(kernel_radius); sig = rad / 2.0
                yg = cp.arange(-rad, rad + 1, dtype=cp.float32)[:, None]
                xg = cp.arange(-rad, rad + 1, dtype=cp.float32)[None, :]
                kg = cp.exp(-(xg * xg + yg * yg) / (2.0 * sig * sig))
                kg /= cp.sum(kg)
                Fk = _centred_kernel_fft(kg, phi_g.shape, cp)
                phi_g = cp.fft.ifft2(cp.fft.fft2(phi_g) * Fk).real.astype(cp.float32)
                tau_g = cp.fft.ifft2(cp.fft.fft2(tau_g) * Fk).real.astype(cp.float32)
                tau_g = cp.maximum(tau_g, cp.float32(0.0))

            A_gpu = cp.exp(-tau_g + 1j * phi_g).astype(cp.complex64)
            partial[out_idx] = A_gpu.get()
            cp.get_default_memory_pool().free_all_blocks()

        jobs = []
        start = 1
        for gid in range(n_gpus):
            n_chunk = chunks_per_gpu + (1 if gid < remainder else 0)
            jobs.append((gid, worker, (gid, range(start, start + n_chunk), gid)))
            start += n_chunk
        self._run_gpu_workers(jobs, "column transmission map")

        # Combine multiplicatively (independent chunk products)
        A_total = np.ones((NyB, NzB), np.complex64)
        for p in partial:
            A_total *= p
        return A_total
    
    def atomic_transmission(self, sample, detector, stage,
                            use_gpu=True, kernel_radius=0,
                            padding_mode="edge", pad_constant=0.0,
                            n_slices=None, target_phase_step=0.1,
                            pad_factor=2, absorption_multiplier=1.0,
                            multislice=False, forward_window=False):
        """
        Compute the transmitted field, by projection (default) or true multislice.

        Projection: E <- E * A_k(u,v) for k = 0..n_slices-1, where
        A_k = exp(-tau_k + i*phi_k), with no propagation between slices.
        Multislice (multislice=True): symmetric splitting, the field is
        propagated by the angular spectrum over half a slice, multiplied by
        A_k at the slice centre, and so on, ending half a slice later at the
        exit surface; the slice count is the larger of the linear-regime count
        and thickness / (h^2 / lambda), h the beam-grid spacing, so no slice is
        thicker than the depth over which one grid cell stays resolved.
        Without the drifts the two are identical. After the exit surface,
        E_exit(u,v) is bilinearly resampled to detector pixels, with an
        optional free-space hop if the detector plane is offset from the exit
        plane. Distant detectors take the Fresnel route instead: when every
        pixel lies at least N h^2 / lambda beyond the exit surface (N the
        larger beam-grid dimension, h the larger spacing), the Fresnel
        integral of E_exit is evaluated directly at each pixel
        (_fresnel_exit_to_pixels), with no resampling and no propagation on
        the detector grid; pixels outside the exit wave's angular band,
        |u/z| > lambda/(2 du) or |v/z| > lambda/(2 dv), receive zero.

        Args:
            sample: Chunked atoms with species; used by the slice-integral helpers.
            detector: Object providing shape=(Ny, Nz) and pixel_coordinates (3, Ny*Nz)
                in Angstrom; Ny = width, Nz = height.
            stage: Rigid transform with rotation (3x3) and translation (3,) in Angstrom.
            use_gpu (bool, optional): Use GPU for slice integrals and propagation
                when CuPy is available. Defaults to True.
            kernel_radius (int, optional): Gaussian blur radius (pixels) applied to
                per-slice maps. Defaults to 0.
            padding_mode (str, optional): Padding policy for exit-to-detector propagation.
                One of "edge" or "constant". Defaults to "edge".
            pad_constant (float, optional): Constant pad value when padding_mode="constant".
                Defaults to 0.0.
            n_slices (int or None, optional): Number of slices. If None, auto-selected
                via _auto_slice_count_linear_regime with target_phase_step.
            target_phase_step (float, optional): Per-slice linear-regime target
                (radians / unitless) for auto-slicer. Defaults to 0.1.
            pad_factor (float, optional): Minimum multiplicative padding for
                angular-spectrum FFT sizes (>= 1). Defaults to 2.
            absorption_multiplier (float, optional): Multiplicative factor applied to
                the absorption coefficient (beta / imaginary part of refractive index).
                1.0 = physical absorption, 0.0 = no absorption, >1.0 = enhanced.
                Defaults to 1.0.
            multislice (bool, optional): Propagate between slices (see above).
                The drifts use padding_mode, pad_constant and pad_factor.
                Defaults to False (projection).
            forward_window (bool, optional): Smooth the slice maps with the
                Gaussian of the forward window (set_forward_window), so this
                term and the kinematic sum share every scattering vector
                exactly. atomic_direct_interaction sets it when both terms are
                computed in window mode. The hand-over assumes Q_par negligible
                across a slice, i.e. slices no thicker than h^2 / lambda; in
                projection (multislice=False) the whole sample acts as one
                slice, so a warning is logged when its thickness t along the
                beam gives t lambda / h^2 > 1 (h the larger beam-grid spacing).
                Defaults to False.

        Returns:
            np.ndarray: Complex64 array of shape (Nz, Ny) with the exit field sampled
                on the detector (after optional free-space hop).

        Note:
            - Zero/degenerate thickness: falls back to single-slice A(u,v).
            - Detector pixels projected to (u,v) via beam basis; out-of-bounds get 0.
            - Detector offset: propagates by signed offset distance using
              detector.pixel_size if available, else estimates from (u,v).
            - All geometry in Angstrom internally; propagation converts to meters.
        """
        use_gpu = bool(use_gpu and (cp is not None))

        # Beam grid info (angstrom units)
        NyB, NzB = int(self._beam_Ny), int(self._beam_Nz)
        du_A = float(self._beam_du)
        dv_A = float(self._beam_dv)

        # Depth bounds in angstrom along the beam direction
        s_min_A, s_max_A = self._compute_global_depth_bounds(sample, stage)
        thickness_A = float(max(0.0, s_max_A - s_min_A))

        two_pi = 2.0 * np.pi
        lam_A = float(self._wavelength) * 1e10
        kA = two_pi / lam_A

        # The window's hand-over assumes Q_par negligible across a slice; in
        # projection the whole sample is one slice, which needs t <~ h^2/lambda.
        if forward_window and not multislice and thickness_A > 0.0 and self.forward_window_params() is not None:
            h_A = float(max(du_A, dv_A))
            ratio = thickness_A * lam_A / (h_A * h_A)
            if ratio > 1.0:
                self._log("normal", f"[transmission] warning: the forward window assumes Q_par negligible "
                                    f"across a slice, and in projection the whole sample (t = {thickness_A:.4g} A "
                                    f"along the beam) is one slice: t lambda / h^2 = {ratio:.3g} > 1 "
                                    f"(h = {h_A:.4g} A). Pass multislice=True (tr_kwargs of "
                                    f"atomic_direct_interaction) for slices of at most h^2 / lambda")

        # -------- Auto-slice selection for linear per-slice increments --------
        delta_list = None
        beta_list = None
        edges_A = None

        abs_m = float(absorption_multiplier)

        if thickness_A <= 0.0:
            n_final = 1
        else:
            if n_slices is None:
                n_final, edges_A, delta_list, beta_list, _ = self._auto_slice_count_linear_regime(
                    sample=sample,
                    stage=stage,
                    kernel_radius=kernel_radius,
                    target_step=float(target_phase_step),
                    use_gpu=use_gpu,
                    max_slices=2048,
                    n_init=None,
                    absorption_multiplier=abs_m
                )
            else:
                n_final = int(max(1, n_slices))
            if multislice:
                # No slice thicker than h^2 / lambda (h: beam-grid spacing).
                h_A = float(min(du_A, dv_A))
                n_ms = int(np.ceil(thickness_A / (h_A * h_A / lam_A)))
                if n_ms > 2048:
                    self._log("normal", f"[transmission] multislice: thickness/(h^2/lambda) = {n_ms} "
                                        f"slices, capped at 2048")
                    n_ms = 2048
                if n_ms > n_final:
                    n_final = n_ms
                    edges_A, delta_list, beta_list = None, None, None   # uniform slices, recomputed

        print(f"{n_final} steps used" + (" (multislice)" if multislice else ""))
        
        # -------- Build exit wave on the beam grid (projection-only multislice) --------
        if thickness_A <= 0.0:
            # Zero thickness: no interaction, pass the beam through unchanged
            if use_gpu:
                E_exit = cp.asarray(self._beam_E0_map.astype(np.complex64))
            else:
                E_exit = self._beam_E0_map.astype(np.complex64)
        else:
            # Product of per-slice transmissions only (no intra-slice propagation)
            if edges_A is None:
                edges_A = np.linspace(s_min_A, s_max_A, n_final + 1, dtype=np.float32)

            if use_gpu:
                if delta_list is None or beta_list is None:
                    delta_list, beta_list = self._compute_beam_slice_integrals_gpu(
                        sample, stage, edges_A, kernel_radius
                    )
                # Stack the per-slice delta / beta lists once and copy them
                # in a single H2D transfer.  Copying slice by slice costs
                # 2 * n_final transfers plus a `free_all_blocks` per slice,
                # and both serialize the default stream.
                delta_g = cp.asarray(np.stack(delta_list, axis=0))   # (nS, NyB, NzB)
                beta_g  = cp.asarray(np.stack(beta_list,  axis=0))
                if forward_window and self.forward_window_params() is not None:
                    delta_g = self._window_gaussian_filter(delta_g, cp)
                    beta_g = cp.maximum(self._window_gaussian_filter(beta_g, cp), cp.float32(0.0))
                E = cp.asarray(self._beam_E0_map.astype(np.complex64))
                if multislice:
                    ms_kernel = self.build_propagation_multiplier_kernel()
                    ds_A = np.diff(np.asarray(edges_A, dtype=np.float64))

                    def _drift(F, d_A):
                        # beam-grid arrays are (Ny, Nz): axis 0 has du, axis 1 has dv
                        return self._angular_spectrum_propagate_gpu(
                            F, dv_A * 1e-10, du_A * 1e-10, float(d_A) * 1e-10, ms_kernel,
                            pad_factor=pad_factor, padding_mode=padding_mode, pad_constant=pad_constant)
                for k in range(n_final):
                    if multislice:
                        E = _drift(E, 0.5 * ds_A[k] + (0.5 * ds_A[k - 1] if k > 0 else 0.0))
                    phi_k = (-kA * delta_g[k]).astype(cp.float32)
                    tau_k = cp.maximum((kA * abs_m * beta_g[k]).astype(cp.float32),
                                       cp.float32(0.0))
                    arg_k = cp.empty_like(phi_k, dtype=cp.complex64)
                    arg_k.real = -tau_k
                    arg_k.imag = phi_k
                    E = (E * cp.exp(arg_k)).astype(cp.complex64)
                if multislice:
                    E = _drift(E, 0.5 * ds_A[-1])
                del delta_g, beta_g
                E_exit = E
            else:
                if delta_list is None or beta_list is None:
                    delta_list, beta_list = self._compute_beam_slice_integrals_cpu(
                        sample, stage, edges_A, kernel_radius
                    )
                if forward_window and self.forward_window_params() is not None:
                    delta_list = list(self._window_gaussian_filter(np.stack(delta_list, axis=0), np))
                    beta_list = list(np.maximum(self._window_gaussian_filter(np.stack(beta_list, axis=0), np),
                                                np.float32(0.0)))
                E = self._beam_E0_map.astype(np.complex64)
                if multislice:
                    ffi_ms, lib_ms = self.compile_propagation_multiplier_cffi()
                    ds_A = np.diff(np.asarray(edges_A, dtype=np.float64))

                    def _drift(F, d_A):
                        return np.asarray(self._angular_spectrum_propagate_cpu(
                            F, dv_A * 1e-10, du_A * 1e-10, float(d_A) * 1e-10, lib_ms, ffi_ms,
                            pad_factor=pad_factor, padding_mode=padding_mode, pad_constant=pad_constant),
                            dtype=np.complex64)
                for k in range(n_final):
                    if multislice:
                        E = _drift(E, 0.5 * ds_A[k] + (0.5 * ds_A[k - 1] if k > 0 else 0.0))
                    phi_k = (-kA * delta_list[k]).astype(np.float32)
                    tau_k = (kA * abs_m * beta_list[k]).astype(np.float32)
                    tau_k = np.maximum(tau_k, np.float32(0.0))
                    arg_k = np.empty_like(phi_k, dtype=np.complex64)
                    arg_k.real = -tau_k
                    arg_k.imag = phi_k
                    A_k = np.exp(arg_k)
                    E = (E * A_k).astype(np.complex64)
                if multislice:
                    E = _drift(E, 0.5 * ds_A[-1])
                E_exit = E

        # -------- Distant detectors: single-FFT Fresnel transform on the detector pixels --------
        # Beyond N h^2 / lambda the input chirp exp(i k r^2 / 2z) is resolved on
        # the beam grid and the Fresnel integral is evaluated directly at each
        # pixel (no resampling, no detector-grid propagation); nearer, the
        # angular-spectrum route below applies.
        far_geo = self._fresnel_far_geometry(detector, s_max_A, du_A, dv_A, NyB, NzB, lam_A)
        if far_geo is not None:
            return self._fresnel_exit_to_pixels(E_exit, far_geo, du_A, dv_A, NyB, NzB, lam_A, use_gpu)

        # -------- Resample E_exit (beam grid) to detector pixels by bilinear interpolation --------
        Ny, Nz = detector.shape
        pix = detector.pixel_coordinates  # (3, Ny*Nz) in angstrom

        if use_gpu:
            pix_g = pix if isinstance(pix, cp.ndarray) else cp.asarray(pix)
            e1g = cp.asarray(self._beam_e1)
            e2g = cp.asarray(self._beam_e2)

            # transverse coordinates of each detector pixel
            u = pix_g[0] * e1g[0] + pix_g[1] * e1g[1] + pix_g[2] * e1g[2]
            v = pix_g[0] * e2g[0] + pix_g[1] * e2g[1] + pix_g[2] * e2g[2]

            # beam-grid fractional indices
            iu = u / cp.float32(du_A) + cp.float32(self._beam_uc)
            iv = v / cp.float32(dv_A) + cp.float32(self._beam_vc)

            # in-bounds mask
            mask = (iu >= 0.0) & (iu <= (NyB - 1)) & (iv >= 0.0) & (iv <= (NzB - 1))

            # neighbors and weights
            i0 = cp.floor(iu).astype(cp.int64); j0 = cp.floor(iv).astype(cp.int64)
            i1 = cp.clip(i0 + 1, 0, NyB - 1); j1 = cp.clip(j0 + 1, 0, NzB - 1)
            fu = (iu - i0).astype(cp.float32); fv = (iv - j0).astype(cp.float32)

            Eb = E_exit if isinstance(E_exit, cp.ndarray) else cp.asarray(E_exit)
            idx00 = (i0 * NzB + j0).astype(cp.int64)
            idx01 = (i0 * NzB + j1).astype(cp.int64)
            idx10 = (i1 * NzB + j0).astype(cp.int64)
            idx11 = (i1 * NzB + j1).astype(cp.int64)

            E00 = Eb.ravel()[idx00]; E01 = Eb.ravel()[idx01]
            E10 = Eb.ravel()[idx10]; E11 = Eb.ravel()[idx11]

            one = cp.float32(1.0)
            E_det_exit = (E00 * (one - fu) * (one - fv) +
                        E01 * (one - fu) * fv +
                        E10 * fu * (one - fv) +
                        E11 * fu * fv).astype(cp.complex64)

            # zero out-of-bounds
            E_det_exit = cp.where(mask, E_det_exit, cp.complex64(0.0 + 0.0j))
            E_det_exit = E_det_exit.reshape(Nz, Ny)
        else:
            pix_cpu = pix.get() if (cp is not None and isinstance(pix, cp.ndarray)) else np.asarray(pix)
            e1 = self._beam_e1; e2 = self._beam_e2

            u = pix_cpu[0] * e1[0] + pix_cpu[1] * e1[1] + pix_cpu[2] * e1[2]
            v = pix_cpu[0] * e2[0] + pix_cpu[1] * e2[1] + pix_cpu[2] * e2[2]

            iu = u / du_A + self._beam_uc
            iv = v / dv_A + self._beam_vc

            mask = (iu >= 0.0) & (iu <= (NyB - 1)) & (iv >= 0.0) & (iv <= (NzB - 1))

            i0 = np.floor(iu).astype(np.int64); j0 = np.floor(iv).astype(np.int64)
            i1 = np.clip(i0 + 1, 0, NyB - 1); j1 = np.clip(j0 + 1, 0, NzB - 1)
            fu = (iu - i0).astype(np.float32); fv = (iv - j0).astype(np.float32)

            Eb = np.asarray(E_exit).ravel()
            idx00 = (i0 * NzB + j0).astype(np.int64)
            idx01 = (i0 * NzB + j1).astype(np.int64)
            idx10 = (i1 * NzB + j0).astype(np.int64)
            idx11 = (i1 * NzB + j1).astype(np.int64)

            E00 = Eb[idx00]; E01 = Eb[idx01]; E10 = Eb[idx10]; E11 = Eb[idx11]
            E_det_exit = (E00 * (1.0 - fu) * (1.0 - fv) +
                        E01 * (1.0 - fu) * fv +
                        E10 * fu * (1.0 - fv) +
                        E11 * fu * fv).astype(np.complex64)
            E_det_exit[~mask] = 0.0 + 0.0j
            E_det_exit = E_det_exit.reshape(Nz, Ny)

        # -------- Optional free-space hop from exit plane to detector plane --------
        k_hat = (self._direction / np.linalg.norm(self._direction)).astype(np.float32)

        if use_gpu:
            pix_cpu_for_s = pix if isinstance(pix, np.ndarray) else pix.get()
        else:
            pix_cpu_for_s = np.asarray(pix)

        s_det = (pix_cpu_for_s[0, :] * k_hat[0] +
                pix_cpu_for_s[1, :] * k_hat[1] +
                pix_cpu_for_s[2, :] * k_hat[2]).astype(np.float64)

        s_det_min = float(np.min(s_det))
        s_det_max = float(np.max(s_det))
        s_det_mean = float(np.mean(s_det))
        plane_span_A = s_det_max - s_det_min
        tol_plane_A = max(1e-3, 1e-6 * abs(s_det_mean))
        tol_off_A = 1e-3

        dz_A = s_det_mean - float(s_max_A)
        need_propagation = False
        if plane_span_A <= tol_plane_A:
            need_propagation = (abs(dz_A) > tol_off_A)
        else:
            # Non-planar detector: propagate by mean offset
            need_propagation = (abs(dz_A) > tol_off_A)

        if not need_propagation:
            return (E_det_exit.get() if (use_gpu and isinstance(E_det_exit, cp.ndarray)) else E_det_exit).astype(np.complex64)

        # Propagate full detector field by dz using the detector sampling
        dz_m = float(dz_A) * 1e-10

        # Prefer detector.pixel_size if available; fallback to estimating from geometry
        def _estimate_dy_dz_from_uv(u_flat, v_flat, nz, ny):
            u_img = u_flat.reshape(nz, ny)
            v_img = v_flat.reshape(nz, ny)
            # dy corresponds to change of u across cols; dz corresponds to change of v across rows
            du_cols = np.abs(u_img[:, 1:] - u_img[:, :-1]).ravel()
            dv_rows = np.abs(v_img[1:, :] - v_img[:-1, :]).ravel()
            dy_A_est = float(np.median(du_cols)) if du_cols.size else 0.0
            dz_A_est = float(np.median(dv_rows)) if dv_rows.size else 0.0
            # Safety fallback
            if not np.isfinite(dy_A_est) or dy_A_est <= 0.0:
                dy_A_est = du_A
            if not np.isfinite(dz_A_est) or dz_A_est <= 0.0:
                dz_A_est = dv_A
            return dy_A_est * 1e-10, dz_A_est * 1e-10

        # Determine dy, dz (meters) for the detector grid
        have_psize = hasattr(detector, "pixel_size")
        dy_m = dz_m2 = None
        if have_psize:
            try:
                ps_y, ps_z = detector.pixel_size   # (dy, dz) lab frame in Angstroms
                dy_m = float(ps_y) * 1e-10         # col spacing = lab Y spacing
                dz_m2 = float(ps_z) * 1e-10        # row spacing = lab Z spacing
            except Exception:
                dy_m = dz_m2 = None

        if use_gpu:
            e1l = self._beam_e1; e2l = self._beam_e2
            u = pix_cpu_for_s[0] * e1l[0] + pix_cpu_for_s[1] * e1l[1] + pix_cpu_for_s[2] * e1l[2]
            v = pix_cpu_for_s[0] * e2l[0] + pix_cpu_for_s[1] * e2l[1] + pix_cpu_for_s[2] * e2l[2]
            if (dy_m is None) or (dz_m2 is None) or (dy_m <= 0.0) or (dz_m2 <= 0.0):
                dy_m, dz_m2 = _estimate_dy_dz_from_uv(u, v, Nz, Ny)
        else:
            # u, v already computed above for CPU branch
            if (dy_m is None) or (dz_m2 is None) or (dy_m <= 0.0) or (dz_m2 <= 0.0):
                dy_m, dz_m2 = _estimate_dy_dz_from_uv(u, v, Nz, Ny)

        if use_gpu:
            prop_kernel = self.build_propagation_multiplier_kernel()
            E_gpu = E_det_exit if isinstance(E_det_exit, cp.ndarray) else cp.asarray(E_det_exit)
            E_gpu = self._angular_spectrum_propagate_gpu(
                field=E_gpu, dy=dy_m, dz=dz_m2, z=dz_m, kernel=prop_kernel,
                step_max=0.02, pad_factor=float(pad_factor),
                padding_mode=str(padding_mode), pad_constant=float(pad_constant)
            )
            return E_gpu.get().astype(np.complex64)
        else:
            ffi, lib = self.compile_propagation_multiplier_cffi()
            E_out = self._angular_spectrum_propagate_cpu(
                field=E_det_exit, dy=dy_m, dz=dz_m2, z=dz_m, lib=lib, ffi=ffi,
                step_max=0.02, pad_factor=float(pad_factor),
                padding_mode=str(padding_mode), pad_constant=float(pad_constant)
            )
            return E_out.astype(np.complex64)
    # -------------------------------------    
    
    # -------------------------------------
    # Atomic master
    def atomic_direct_interaction(self, sample, detector, stage,
                                scattering=True, sc_kwargs=None,
                                transmission=False, tr_kwargs=None,
                                use_gpu=True):
        """
        Compute the scattering and/or transmission field and write the sum to
        the detector.

        Args:
            sample: Sample with the chunk accessors the backends need.
            detector: Provides shape (Ny, Nz), pixel_coordinates and
                input_pixel_values(array).
            stage: Rigid transform (rotation 3x3, translation 3).
            scattering (bool): Include the kinematic scattering term.
            sc_kwargs (dict or None): Keyword arguments forwarded to
                atomic_scattering_kinematic (e.g. offset, use_depth_ein,
                apply_polarization, spherical_decay, remove_forward, use_gpu).
            transmission (bool): Include the transmission term.
            tr_kwargs (dict or None): Keyword arguments forwarded to
                atomic_transmission (e.g. kernel_radius, padding_mode,
                pad_constant, n_slices, absorption_multiplier, use_gpu).
            use_gpu (bool): Not used here; set use_gpu inside sc_kwargs or
                tr_kwargs to control each backend.

        Returns:
            None. The complex64 field of shape (Nz, Ny) is written via
            detector.input_pixel_values: with both terms, the field itself,
            relative to the incident amplitude; with the kinematic term alone,
            R0 times the field (see below).

        When both terms are enabled, the kinematic sum removes the forward
        scattering that the transmission term already carries (remove_forward
        defaults to True then; pass it in sc_kwargs to override). In window mode
        (set_forward_window) the transmission maps get the window's Gaussian.
        The kinematic term alone is returned in its far-field convention
        (+r_e sum f exp(i Phi) R0/r, i.e. R0 times the field without the sign of
        the Thomson factor, R0 = |r_pixel| in metres), and the transmission term
        alone as the envelope of the carrier exp(i k x). When both are computed
        the kinematic term is multiplied by -1/R0 and the transmission term by
        exp(i k x_pixel), so the sum is the field itself, relative to the
        incident amplitude, as in Eq. (coupled_total). The kinematic term then
        also defaults to spherical_decay=True (pass it in sc_kwargs to
        override): the kernels return R0/r per pair, so after the division by
        R0 each pair carries its own 1/r; with spherical_decay=False every pair
        would get the 1/R0 of the pixel seen from the lab origin. (The GPU fast
        kernel refers R0/r to each chunk's local origin r0 when it uses one,
        at R0 >= 1 mm, which leaves a relative amplitude error of order
        |r0|/R0.)
        """
        Ny, Nz = detector.shape
        final_field = np.zeros((Nz, Ny), dtype=np.complex64)

        # Both terms carry the forward scattering: remove it from the kinematic
        # sum unless the caller says otherwise, and in window mode smooth the
        # transmission maps with the same window so the two terms hand over.
        if scattering and transmission:
            sc_kwargs = dict(sc_kwargs or {})
            tr_kwargs = dict(tr_kwargs or {})
            sc_kwargs.setdefault("remove_forward", True)
            # Each pair's own 1/r: the kernels return R0/r, and the division
            # by R0 below leaves 1/r.
            sc_kwargs.setdefault("spherical_decay", True)
            if sc_kwargs["remove_forward"] and self.forward_window_params() is not None:
                tr_kwargs.setdefault("forward_window", True)
            # The transmission term is evaluated at the nominal pixel positions
            # in double; refer the kinematic term's absolute phase to the same
            # positions and wavenumber (the GPU kernels round both to float32).
            sc_kwargs.setdefault("nominal_phase", True)

        # -------- Compute and combine terms --------
        if scattering:
            # Tells atomic_scattering_kinematic whether the transmission term
            # carries the band its forward removal takes out.
            self._with_transmission_term = bool(transmission)
            try:
                sc_field = self.atomic_scattering_kinematic(
                    sample=sample,
                    detector=detector,
                    stage=stage,
                    **(sc_kwargs or {})
                )
            finally:
                self._with_transmission_term = False
            sc_field = np.asarray(sc_field, dtype=np.complex128)
            if transmission:
                # The kinematic kernels return +r_e sum f exp(i Phi) (R0 / r):
                # R0 times the field (R0 = |r_pixel| in metres), with the
                # Thomson factor's sign left out, which intensities do not see.
                # The transmission term is the field itself. Divide by R0 and
                # restore the -r_e of Thomson scattering (Eq. coupled_total)
                # so the forward scattering of the two terms is the same wave.
                R0_m = np.sqrt(np.sum(np.asarray(detector.pixel_coordinates, dtype=np.float64) ** 2,
                                      axis=0)).reshape(Nz, Ny) * 1e-10
                sc_field = -sc_field / np.where(R0_m > 0, R0_m, 1.0)
            final_field += sc_field.astype(np.complex64)

        if transmission:
            tx_field = self.atomic_transmission(
                sample=sample,
                detector=detector,
                stage=stage,
                **(tr_kwargs or {})
            )
            tx_field = np.asarray(tx_field, dtype=np.complex128)
            if scattering:
                # The transmission term is the envelope of the carrier exp(i k x)
                # (its propagator drops the carrier); the kinematic phases carry
                # the full k (x_j + r) from the plane x = 0. Restore the carrier
                # at each pixel, in double, so the two terms add coherently.
                x_A = np.asarray(detector.pixel_coordinates, dtype=np.float64)[0].reshape(Nz, Ny)
                k_A = 2.0 * np.pi / (float(self._wavelength) * 1e10)
                tx_field = tx_field * np.exp(1j * np.mod(k_A * x_A, 2.0 * np.pi))
            final_field += tx_field.astype(np.complex64)

        detector.input_pixel_values(final_field)
    # -------------------------------------
    
    # -------------------------------------
    # Wavefield propagation
    def _angular_spectrum_propagate_gpu(
            self, field, dy, dz, z, kernel,
            step_max=None, pad_factor=1.0,
            padding_mode: str = "edge",
            pad_constant: float = 0.0,
            cos_theta: float = 1.0,
            k_g_axis: float = None,
            k_g_perp_y: float = 0.0,
            k_g_perp_z: float = 0.0,
        ):
        """
        Band-limited angular-spectrum propagation on the GPU.

        The field is padded symmetrically to the size from _choose_optimal_pad
        (power of two, at least pad_factor times larger, sized for the full
        distance), then FFT -> transfer function (CUDA kernel) -> IFFT, and
        centre-cropped back to (Nz, Ny).  The whole distance is one step
        whenever the padded grid samples the transfer function without
        aliasing (|z| <= z_max = N_pad d^2 / lambda, see _alias_free_step):
        the transfer function is exact at any z, and every extra step would
        crop the field again, acting as a repeated hard aperture.  When the
        padded size hits its cap and |z| exceeds z_max, the distance is split
        automatically into ceil(|z| / z_max) alias-free sub-steps.  A finite
        step_max replaces the automatic limit for callers that want to fix the
        step length themselves (including forcing a single step).

        Args:
            field: Complex (Nz, Ny) array, NumPy or CuPy.
            dy, dz: Pixel size along Y (width) and Z (height) in metres.
            z (float): Propagation distance in metres, may be negative.
            kernel: "prop_mul_kernel" from build_propagation_multiplier_kernel.
            step_max (float or None): Maximum sub-step distance in metres;
                None (default) uses the automatic alias-free limit, a value
                overrides it.
            pad_factor (float): Minimum padding factor (>= 1).
            padding_mode (str): "edge" replicates edges, "constant" uses pad_constant.
            cos_theta, k_g_axis, k_g_perp_y, k_g_perp_z: Carrier wavevector of
                the field in rad/m. If k_g_axis is None it is taken as
                k*cos_theta with zero transverse components.

        Returns:
            cupy.ndarray: complex64 field after propagation, shape (Nz, Ny).

        Raises RuntimeError without CuPy.
        """
        if cp is None:
            raise RuntimeError('CuPy required for GPU propagation')

        # Sub-stepping: automatic alias-free limit of the padded grid, further
        # capped by step_max when a caller asks for it
        z = float(z)
        F0 = cp.asarray(field, dtype=cp.complex64)
        Nz, Ny = int(F0.shape[0]), int(F0.shape[1])
        if step_max is None:
            step_limit = self._alias_free_step(Ny, Nz, dy, dz, self._wavelength, z, pad_factor)
        else:
            step_limit = float(step_max)     # explicit request overrides the automatic limit
        if abs(z) > step_limit:
            n = int(np.ceil(abs(z) / step_limit))
            dz_step = z / n
            out = F0
            for _ in range(n):
                out = self._angular_spectrum_propagate_gpu(
                    out, dy, dz, dz_step, kernel,
                    step_max=step_limit, pad_factor=pad_factor,
                    padding_mode=padding_mode, pad_constant=pad_constant,
                    cos_theta=cos_theta,
                    k_g_axis=k_g_axis, k_g_perp_y=k_g_perp_y, k_g_perp_z=k_g_perp_z,
                )
            return out

        # Symmetric padding from sampling, distance and pad_factor
        Ny2, Nz2 = self._choose_optimal_pad(
            Ny, Nz, float(dy), float(dz), float(self._wavelength), float(z),
            safety=1.1, enforce_pow2=True, min_pad_factor=max(1.0, float(pad_factor))
        )
        z0 = (Nz2 - Nz) // 2
        y0 = (Ny2 - Ny) // 2

        pmode = (padding_mode or "edge").lower()
        if pmode == "constant":
            Fp = cp.full((Nz2, Ny2), complex(pad_constant), dtype=cp.complex64)
            Fp[z0:z0+Nz, y0:y0+Ny] = F0
        else:
            pad_spec = ((z0, Nz2 - Nz - z0), (y0, Ny2 - Ny - y0))
            Fp = cp.pad(F0, pad_spec, mode='edge')

        # k-grids in rad/m, unshifted to match fft2 ordering
        k  = 2.0 * np.pi / float(self._wavelength)
        ky = (2.0 * np.pi) * cp.fft.fftfreq(Ny2, d=float(dy)).astype(cp.float32)
        kz = (2.0 * np.pi) * cp.fft.fftfreq(Nz2, d=float(dz)).astype(cp.float32)

        # Without k_g_axis, assume a tilted beam with no transverse carrier:
        # k_g_axis = k*cos_theta, k_g_perp = 0.
        if k_g_axis is None:
            k_g_axis_v = float(k) * float(cos_theta)
        else:
            k_g_axis_v = float(k_g_axis)

        Fp = cp.fft.fft2(Fp)

        # Propagator multiply in place
        block = (16, 16)
        grid  = ((Ny2 + block[0] - 1)//block[0],
                (Nz2 + block[1] - 1)//block[1])
        kz0, ph0, ph_ev = self._propagator_phases(k, z, k_g_axis_v, k_g_perp_y, k_g_perp_z)
        kernel(grid, block,
            (ky, kz, cp.float32(k), cp.float32(z),
                np.int32(Ny2), np.int32(Nz2), Fp,
                cp.float32(k_g_perp_y), cp.float32(k_g_perp_z),
                kz0, ph0, ph_ev))

        # Inverse FFT and centre crop
        out = cp.fft.ifft2(Fp)
        return out[z0:z0+Nz, y0:y0+Ny]
    
    def _angular_spectrum_propagate_cpu(
            self, field, dy, dz, z, lib, ffi,
            step_max=None, pad_factor=1.0,
            padding_mode: str = "edge",
            pad_constant: float = 0.0
        ):
        """
        CPU counterpart of _angular_spectrum_propagate_gpu, using
        lib.prop_mul_cpu from compile_propagation_multiplier_cffi. Same
        single-step propagation, padding and cropping; no carrier-tilt
        arguments.

        Args:
            field: Complex (Nz, Ny) array.
            dy, dz: Pixel size along Y (width) and Z (height) in metres.
            z (float): Propagation distance in metres, may be negative.
            lib, ffi: CFFI library and FFI object.
            step_max, pad_factor, padding_mode, pad_constant: As in the GPU version.

        Returns:
            np.ndarray: complex64 field after propagation, shape (Nz, Ny).
        """
        z = float(z)
        F0 = np.asarray(field, dtype=np.complex64, order='C')
        Nz, Ny = int(F0.shape[0]), int(F0.shape[1])
        # Automatic alias-free sub-stepping (see _alias_free_step) unless the
        # caller fixes the step length explicitly
        if step_max is None:
            step_limit = self._alias_free_step(Ny, Nz, dy, dz, self._wavelength, z, pad_factor)
        else:
            step_limit = float(step_max)
        if abs(z) > step_limit:
            n = int(np.ceil(abs(z) / step_limit))
            dz_step = z / n
            out = F0
            for _ in range(n):
                out = self._angular_spectrum_propagate_cpu(
                    out, dy, dz, dz_step, lib, ffi,
                    step_max=step_limit, pad_factor=pad_factor,
                    padding_mode=padding_mode, pad_constant=pad_constant
                )
            return out

        # Symmetric padding
        Ny2, Nz2 = self._choose_optimal_pad(
            Ny, Nz, float(dy), float(dz), float(self._wavelength), float(z),
            safety=1.1, enforce_pow2=True, min_pad_factor=max(1.0, float(pad_factor))
        )
        z0 = (Nz2 - Nz) // 2
        y0 = (Ny2 - Ny) // 2

        pmode = (padding_mode or "edge").lower()
        if pmode == "constant":
            Fp = np.full((Nz2, Ny2), pad_constant + 0j, dtype=np.complex64)
            Fp[z0:z0+Nz, y0:y0+Ny] = F0
        else:
            pad_spec = ((z0, Nz2 - Nz - z0), (y0, Ny2 - Ny - y0))
            Fp = np.pad(F0, pad_spec, mode='edge')

        # Spectral axes (rad/m); prop_mul_cpu reads them as contiguous float*
        k  = np.float32(2.0 * np.pi / float(self._wavelength))
        ky = np.ascontiguousarray((2.0*np.pi) * np.fft.fftfreq(Ny2, d=float(dy)).astype(np.float32),
                                  dtype=np.float32)
        kz = np.ascontiguousarray((2.0*np.pi) * np.fft.fftfreq(Nz2, d=float(dz)).astype(np.float32),
                                  dtype=np.float32)

        # prop_mul_cpu reads the spectrum as interleaved float32 pairs, but
        # NumPy 1.x computes fft2 in double and returns complex128, whose bytes
        # it would misread: cast to contiguous complex64 (a no-op on NumPy 2,
        # which keeps complex64).
        Fp = np.ascontiguousarray(np.fft.fft2(Fp), dtype=np.complex64)

        # Propagator multiply in place
        lib.prop_mul_cpu(
            np.int32(Ny2), np.int32(Nz2),
            ffi.cast('const float*', ky.ctypes.data),
            ffi.cast('const float*', kz.ctypes.data),
            k, np.float32(z),
            ffi.cast('float*', Fp.ctypes.data)
        )

        # Inverse FFT and center crop
        out = np.fft.ifft2(Fp)
        return out[z0:z0+Nz, y0:y0+Ny]

    # -------------------------------------
    # Expanding-grid propagation
    @staticmethod
    def _fit_curvature(E, d, axis, k, xp):
        """Wavefront radius along one axis of a field: intensity-weighted fit of the local wavevector
        Im(E* dE/dx)/|E|^2 (spectral derivative) to a + (k/R) x. Returns R in metres (inf when the
        quadratic phase across the bright region is below 0.5 rad)."""
        n = E.shape[axis]
        kk = 2.0 * np.pi * xp.fft.fftfreq(n, d=d)
        shape = [1, 1]
        shape[axis] = n
        kk = kk.reshape(shape)
        dE = xp.fft.ifft(1j * kk * xp.fft.fft(E, axis=axis), axis=axis)
        I = xp.abs(E) ** 2
        w = I * (I > 1e-3 * I.max())
        g = xp.imag(xp.conj(E) * dE) / xp.maximum(I, 1e-300)
        x = ((xp.arange(n) - (n - 1) / 2.0) * d).reshape(shape)
        x = xp.broadcast_to(x, E.shape)
        sw = w.sum()
        if float(sw) <= 0.0:
            return np.inf
        xm, gm = (w * x).sum() / sw, (w * g).sum() / sw
        cov = (w * (x - xm) * (g - gm)).sum() / sw
        var = (w * (x - xm) ** 2).sum() / sw
        if float(var) <= 0.0:
            return np.inf
        b = float(cov / var)                        # = k / R
        half = float(xp.sqrt(var)) * 2.0            # ~ half-width of the bright region
        if abs(b) * half * half / 2.0 < 0.5:
            return np.inf
        return k / b

    def propagate_expanding(self, field, dy, dz, z, max_pixels=None, n_steps=None, tol=1e-6,
                            use_gpu=True, return_info=False):
        """
        Free-space propagation over z on a grid that grows with the field and keeps its number of
        pixels (or up to max_pixels per axis): the expanding-grid mode of the propagator.

        The angular-spectrum propagation of _angular_spectrum_propagate_gpu crops every (sub)step
        back to the input grid, so light that leaves the grid is lost and the far field of the grid
        is out of reach. Here each step uses the Fresnel scaling theorem. With the wavefront radius R
        of the field fitted on each axis, u = E exp(-i k x^2 / 2R) is propagated over L/M on the
        input grid, where M = 1 + L/R, and
            E(x, z0 + L) = M^(-1/2) exp(i k x^2 / 2(R + L)) u_{L/M}(x / M)
        on each axis: the output grid has pixels M times larger. The identity is exact in the
        paraxial (Fresnel) approximation for any R; R is chosen to keep u smooth enough to sample: the
        fitted wavefront radius or, on an axis that started flat, the distance from the input plane,
        whichever leaves u with the narrower angular spectrum. The
        transfer function is the paraxial one, exp(-i L kt^2 / 2k), with the carrier exp(ikL) removed
        as in the other propagators; their exact exp(iL(sqrt(k^2 - kt^2) - k)) differs from it by
        L k theta^4 / 8 (theta = kt/k), e.g. 6 mrad for theta = 1 mrad over 1 m at 17 keV. On an
        axis whose field converges (R < 0) or is flat, M = 1 and the step is the plain paraxial one.
        Before each step the envelope is zero-padded so that its spread over L/M (from the angle
        holding 1 - tol of its power) stays inside, up to max_pixels; afterwards the grid is trimmed
        to the region holding 1 - tol of the power, but not below the input size. Padding and
        trimming change each axis by an even number of pixels, so the grid stays centred.

        Since L/M < R, a scaled step reaches any distance: a field that already diverges is taken to
        z in one step. A field without a diverging wavefront on an axis (an aperture, a waist) is
        first stepped plainly, only as far as it still fits max_pixels on that axis, by which point
        it has developed a curvature; the rest is then scaled. n_steps, when given, splits each
        scaled leg geometrically into that many steps. Warnings (in info) report a step whose padding
        was capped by max_pixels.

        Args:
            field: Complex (Nz, Ny) array.
            dy, dz (float): Pixel size along Y and Z in metres.
            z (float): Propagation distance in metres (> 0).
            max_pixels (int or None): Largest number of pixels per axis (default: 4x the input).
            n_steps (int or None): Geometric split of the scaled legs (default: one step).
            tol (float): Power fraction allowed outside the grid, and beyond the angles used.
            use_gpu (bool): CuPy if available.
            return_info (bool): Also return a dict with the steps, magnifications and power.

        Returns:
            (field, dy, dz) with the new pixel sizes, or (field, dy, dz, info).
        """
        xp = cp if (use_gpu and cp is not None) else np
        lam = float(self._wavelength)
        k = 2.0 * np.pi / lam
        E = xp.asarray(field, dtype=xp.complex128)
        Nz0, Ny0 = int(E.shape[0]), int(E.shape[1])
        if max_pixels is None:
            max_pixels = 4 * max(Ny0, Nz0)
        dy, dz, z = float(dy), float(dz), float(z)
        p0 = float((xp.abs(E) ** 2).sum()) * dy * dz
        info = dict(steps=[], power_in=p0)

        def good_size(n, parity=None):
            """FFT-friendly size >= n (a power of two, or 1.25 or 1.5 times one), at most max_pixels,
            with the parity of `parity` when given (so that centred padding and trimming keep the
            grid centre on the same point)."""
            n = int(n)
            m = 1 << max(0, (n - 1).bit_length())
            for c in (m // 2 * 3 // 2, m // 4 * 5 // 2):      # 1.5 and 1.25 times a power of two
                if n <= c < m:
                    m = c
            m = min(max(m, n), int(max_pixels))
            if parity is not None and (m - parity) % 2:
                m = m + 1 if m + 1 <= int(max_pixels) else m - 1
            return m

        def angle_extent(u, d, axis):
            """Spatial frequency (rad/m) holding 1 - tol of the power along one axis."""
            n = u.shape[axis]
            P = (xp.abs(xp.fft.fft(u, axis=axis)) ** 2).sum(axis=1 - axis)
            P = xp.fft.fftshift(P)
            kk = xp.fft.fftshift(2.0 * np.pi * xp.fft.fftfreq(n, d=d))
            c = xp.cumsum(P) / P.sum()
            lo = kk[int(xp.searchsorted(c, tol / 2))]
            hi = kk[min(int(xp.searchsorted(c, 1.0 - tol / 2)), n - 1)]
            return float(max(abs(lo), abs(hi)))

        def pad_to(u, nz, ny):
            """Centred zero padding; the size changes are even, so the grid centre stays put."""
            Nz, Ny = u.shape
            nz, ny = max(nz, Nz), max(ny, Ny)
            nz += (nz - Nz) % 2
            ny += (ny - Ny) % 2
            if (nz, ny) == (Nz, Ny):
                return u
            out = xp.zeros((nz, ny), dtype=u.dtype)
            z0, y0 = (nz - Nz) // 2, (ny - Ny) // 2
            out[z0:z0 + Nz, y0:y0 + Ny] = u
            return out

        def trim(u, nmin_z, nmin_y):
            """Smallest centred window holding 1 - tol of the power on each axis (not below nmin),
            cut symmetrically by an even number of pixels."""
            out = u
            for axis, nmin in ((0, nmin_z), (1, nmin_y)):
                I = xp.abs(out) ** 2
                n = out.shape[axis]
                prof = I.sum(axis=1) if axis == 0 else I.sum(axis=0)
                c = xp.cumsum(prof) / prof.sum()
                a = int(xp.searchsorted(c, tol / 2))
                b = int(xp.searchsorted(c, 1.0 - tol / 2))
                half = max((n - 1) / 2.0 - a, b - (n - 1) / 2.0) + 2
                m = min(good_size(max(nmin, int(np.ceil(2 * half))), parity=n), n)
                m -= (n - m) % 2
                s0 = (n - m) // 2
                out = out[s0:s0 + m, :] if axis == 0 else out[:, s0:s0 + m]
            return out

        def coords(n, d):
            return (xp.arange(n) - (n - 1) / 2.0) * d

        def curved(R):
            return np.isfinite(R) and R > 0

        def step(E, dy, dz, L, Ry, Rz):
            My = 1.0 + L / Ry if curved(Ry) else 1.0
            Mz = 1.0 + L / Rz if curved(Rz) else 1.0
            Ry_s = Ry if curved(Ry) else np.inf
            Rz_s = Rz if curved(Rz) else np.inf
            Nz, Ny = E.shape
            y, zz = coords(Ny, dy)[None, :], coords(Nz, dz)[:, None]
            u = E
            if np.isfinite(Ry_s):
                u = u * xp.exp(-1j * k * y ** 2 / (2.0 * Ry_s))
            if np.isfinite(Rz_s):
                u = u * xp.exp(-1j * k * zz ** 2 / (2.0 * Rz_s))
            Ly, Lz = L / My, L / Mz
            # pad the envelope for its spread over the effective distances
            sy = Ly * angle_extent(u, dy, 1) / k
            sz = Lz * angle_extent(u, dz, 0) / k
            need_y = Ny + 2 * int(np.ceil(1.2 * sy / dy)) + 8
            need_z = Nz + 2 * int(np.ceil(1.2 * sz / dz)) + 8
            ny, nz = good_size(need_y, parity=Ny), good_size(need_z, parity=Nz)
            capped = bool(need_y > ny or need_z > nz)
            u = pad_to(u, nz, ny)
            Nz, Ny = u.shape
            ky = 2.0 * np.pi * xp.fft.fftfreq(Ny, d=dy)[None, :]
            kz = 2.0 * np.pi * xp.fft.fftfreq(Nz, d=dz)[:, None]
            H = xp.exp(-1j * (ky ** 2 * Ly + kz ** 2 * Lz) / (2.0 * k))
            U = xp.fft.ifft2(xp.fft.fft2(u) * H)              # carrier exp(ikL) removed, as elsewhere
            dy2, dz2 = My * dy, Mz * dz
            E2 = U / np.sqrt(My * Mz)
            if np.isfinite(Ry_s):
                E2 = E2 * xp.exp(1j * k * coords(Ny, dy2)[None, :] ** 2 / (2.0 * (Ry_s + L)))
            if np.isfinite(Rz_s):
                E2 = E2 * xp.exp(1j * k * coords(Nz, dz2)[:, None] ** 2 / (2.0 * (Rz_s + L)))
            rec = dict(L=L, Ry=float(Ry), Rz=float(Rz), My=My, Mz=Mz, Ly_eff=Ly, Lz_eff=Lz, shape=[Nz, Ny],
                       pad_capped=capped)
            return E2, dy2, dz2, rec

        def best_R(E, d, axis, cands):
            """Of the candidate radii (inf: none removed), the one that leaves the envelope with the
            narrowest angular spectrum along the axis (the scaling is exact for any R; a narrow
            envelope needs the least padding over its effective distance)."""
            n = E.shape[axis]
            x = coords(n, d).reshape((n, 1) if axis == 0 else (1, n))
            best, ext = np.inf, angle_extent(E, d, axis)
            for R in cands:
                if not curved(R):
                    continue
                e = angle_extent(E * xp.exp(-1j * k * x ** 2 / (2.0 * R)), d, axis)
                if e < ext:
                    best, ext = R, e
            return best

        def flat_reach(E, dy, dz, Ry, Rz):
            """Largest step over which the field still fits max_pixels on its axes without curvature."""
            Nz, Ny = E.shape
            reach = np.inf
            if not curved(Ry):
                ay = angle_extent(E, dy, 1) / k
                if ay > 0:
                    reach = min(reach, 0.5 * (int(max_pixels) - Ny) * dy / 1.2 / ay)
            if not curved(Rz):
                az = angle_extent(E, dz, 0) / k
                if az > 0:
                    reach = min(reach, 0.5 * (int(max_pixels) - Nz) * dz / 1.2 / az)
            return reach

        # Steps: on an axis with a diverging wavefront the scaled step reaches any distance (its
        # effective distance L/M stays below R); an axis without one is stepped plainly, and only as
        # far as the field still fits max_pixels there, after which it has developed a curvature.
        # n_steps, when given, splits each scaled leg geometrically.
        info["warnings"] = []
        done, guard = 0.0, 0
        # an axis that starts without a diverging wavefront (an aperture, a waist) also tries the distance
        # from the input plane as R: diffracted waves curve about it, and with it removed the envelope is
        # the aperture's Fourier transform, smooth and narrow (the intensity-weighted fit is dominated by
        # the flat geometric shadow in the near field; 19 Dec, 2 um aperture at 17 keV)
        flat0_y = not curved(self._fit_curvature(E, dy, 1, k, xp))
        flat0_z = not curved(self._fit_curvature(E, dz, 0, k, xp))
        while done < z * (1.0 - 1e-12):
            guard += 1
            if guard > 64:
                info["warnings"].append("more than 64 steps; stopped short of z")
                break
            Ry = self._fit_curvature(E, dy, 1, k, xp)
            Rz = self._fit_curvature(E, dz, 0, k, xp)
            Ry = best_R(E, dy, 1, [Ry] + ([done] if flat0_y and done > 0 else []))
            Rz = best_R(E, dz, 0, [Rz] + ([done] if flat0_z and done > 0 else []))
            reach = flat_reach(E, dy, dz, Ry, Rz)
            L = z - done
            if n_steps and done > 0:
                L = min(L, done * ((z / done) ** (1.0 / int(n_steps)) - 1.0))
            L = min(L, 0.5 * reach) if np.isfinite(reach) else L
            if L <= 0:
                info["warnings"].append("the field fills max_pixels without a curvature to scale; stopped")
                break
            E, dy, dz, rec = step(E, dy, dz, L, Ry, Rz)
            if rec["pad_capped"]:
                info["warnings"].append(f"step {len(info['steps'])}: padding capped at max_pixels "
                                        "(light may wrap around)")
            E = trim(E, Nz0, Ny0)
            rec["shape_kept"] = list(E.shape)
            info["steps"].append(rec)
            done += L
        info["z_done"] = done
        info["power_out"] = float((xp.abs(E) ** 2).sum()) * dy * dz
        info["shape"] = list(E.shape)
        out = E.astype(xp.complex64)
        return (out, dy, dz, info) if return_info else (out, dy, dz)

    def wavefield_propagation(self, detector, optics,
                              use_gpu=True, step_max=None, pad_factor=1.0,
                              padding_mode: str = "edge",
                              pad_constant: float = 0.0, save_field=True):
        """
        Propagate the detector wavefield through an optics stack.

        Args:
            detector: Provides pixel_size (dy, dz) in Angstrom, shape (Ny, Nz),
                pixel_values (complex64, (Nz, Ny)) and input_pixel_values(array).
            optics: Provides apply_stack(field, dx, dy, wavelength,
                propagate_free_space, use_gpu).
            use_gpu, step_max, pad_factor, padding_mode, pad_constant:
                Free-space propagation controls (see _angular_spectrum_propagate_gpu).
            save_field (bool): Write the result back to the detector; otherwise
                return it.

        Returns:
            None, or the complex64 (Nz, Ny) field when save_field is False.

        Raises ValueError if the detector field or the beam wavelength is unset.
        """
        # Pixel sizes: Angstrom -> metres
        pixel_size = np.asarray(detector.pixel_size, dtype=np.float64)
        dy, dz = pixel_size * 1e-10
        E = detector.pixel_values  # complex64 (Nz, Ny)

        if E is None:
            raise ValueError(
                "detector.pixel_values is None. Run atomic_direct_interaction() first "
                "to populate the detector field before calling wavefield_propagation()."
            )

        if self._wavelength is None:
            raise ValueError(
                "Beam wavelength is not set. Call beam.define_beam() first to set energy/wavelength."
            )

        # Build free-space propagator as a closure so optics need not import beam.
        if use_gpu and cp is not None:
            kernel = self.build_propagation_multiplier_kernel()
            # Returns a device array: apply_stack keeps the field on the GPU
            # between components and downloads once at the end.
            def _propagate_free_space(F, dym, dzm, z):
                return self._angular_spectrum_propagate_gpu(
                    F, dym, dzm, z, kernel,
                    step_max=step_max, pad_factor=pad_factor,
                    padding_mode=padding_mode, pad_constant=pad_constant
                )
        else:
            ffi, lib = self.compile_propagation_multiplier_cffi()
            def _propagate_free_space(F, dym, dzm, z):
                return self._angular_spectrum_propagate_cpu(
                    F, dym, dzm, z, lib, ffi,
                    step_max=step_max, pad_factor=pad_factor,
                    padding_mode=padding_mode, pad_constant=pad_constant
                )

        # Optics uses (dx, dy) = (column, row) spacing.
        E = optics.apply_stack(
            field=E,
            dx=dy,   # column spacing = lab Y pixel size
            dy=dz,   # row spacing = lab Z pixel size
            wavelength=self._wavelength,
            propagate_free_space=_propagate_free_space,
            use_gpu=(use_gpu and (cp is not None))
        )

        if save_field is True:
            detector.input_pixel_values(E.astype(np.complex64))
        else:
            return E.astype(np.complex64)
    # -------------------------------------


# -----------------------------------------------------------------------------
# Fast kinematic kernel
# -----------------------------------------------------------------------------

# Waasmaier-Kirfel layout: params[0:5] = a_i, params[5] = c, params[6:11] = b_i
_WK_A = slice(0, 5)
_WK_C = 5
_WK_B = slice(6, 11)

_KERNEL_CACHE = {}
_TUNE_CACHE = {}


# ---------------------------------------------------------------- kernel text

_HELPERS = r"""
#define TWOPI_H      6.2831854820251465f
#define TWOPI_L     -1.748455531469517e-07f
#define INV_TWOPI_H  0.15915493667125702f
#define PI_H         3.1415927410125732f

__device__ __forceinline__ void two_prod(float a, float b, float& p, float& e)
{ p = a * b; e = fmaf(a, b, -p); }

__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e)
{ s = a + b; float bb = s - a; e = (a - (s - bb)) + (b - bb); }

// Exact dot product of two fp32 vectors as an unevaluated hi+lo pair.
__device__ __forceinline__ void df_dot3(float ax, float ay, float az,
                                        float bx, float by, float bz,
                                        float& hi, float& lo)
{
    float hx, lx; two_prod(ax, bx, hx, lx);
    float hy, ly; two_prod(ay, by, hy, ly);
    float hz, lz; two_prod(az, bz, hz, lz);
    float s1, e1; two_sum(hx, hy, s1, e1);
    float s2, e2; two_sum(s1, hz, s2, e2);
    hi = s2; lo = ((e1 + e2) + (lx + ly)) + lz;
}

__device__ __forceinline__ void sincos_k(float k, float s, float& sn, float& cs)
{
    float xh, xl; two_prod(k, s, xh, xl);
    float q = nearbyintf(fmaf(xh, INV_TWOPI_H, xl * INV_TWOPI_H));
    float r = fmaf(-q, TWOPI_H, xh);
    r = fmaf(-q, TWOPI_L, r);
    r = r + xl;
    if (r > PI_H)       r = fmaf(-1.0f, TWOPI_H, r);
    else if (r < -PI_H) r = fmaf( 1.0f, TWOPI_H, r);
    __sincosf(r, &sn, &cs);
}

// As above with a double-float argument.  The pair must be normalised.
__device__ __forceinline__ void sincos_k_dd(float k, float sh, float sl,
                                            float& sn, float& cs)
{
    float xh, xl; two_prod(k, sh, xh, xl);
    xl = fmaf(k, sl, xl);
    float q = nearbyintf(fmaf(xh, INV_TWOPI_H, xl * INV_TWOPI_H));
    float r = fmaf(-q, TWOPI_H, xh);
    r = fmaf(-q, TWOPI_L, r);
    r = r + xl;
    if (r > PI_H)       r = fmaf(-1.0f, TWOPI_H, r);
    else if (r < -PI_H) r = fmaf( 1.0f, TWOPI_H, r);
    __sincosf(r, &sn, &cs);
}

// Panelled Chebyshev fits in dotv.  fp[] holds NPANEL blocks of (FDEG+1) f0
// coefficients, then lo and the inverse panel width, then, when POL_POLY is
// on, NPANEL blocks of (PDEG+1) coefficients for sqrt(P(dotv)).  The panel
// index and the mapped variable are shared, so the second fit costs PDEG+1
// FMAs and nothing else.
//
// sqrt(P) is folded into a polynomial because the SFU is the limiting unit
// here: the phase already spends two of its ops, and a per-atom-pixel sqrtf
// on top costs about 1.3x.  Only the unpolarized factor (1 + dotv^2)/2 is a
// function of dotv alone; a polarized beam takes the POL_VEC path.
__device__ __forceinline__ void poly_pair(float dotv,
                                          const float* __restrict__ fp,
                                          float& f0v, float& polv)
{
    const int stride = FDEG + 1;
#if NPANEL > 1
    float u = (dotv - fp[NPANEL*stride]) * fp[NPANEL*stride + 1];
    int   pi = (int)u;
    pi = pi < 0 ? 0 : (pi > NPANEL-1 ? NPANEL-1 : pi);
    float x = (u - (float)pi) * 2.0f - 1.0f;
    const float* c = fp + pi*stride;
#else
    const int pi = 0;
    float x = (dotv - fp[stride]) * fp[stride + 1];
    const float* c = fp;
#endif
    float r = c[FDEG];
    #pragma unroll
    for (int i = FDEG - 1; i >= 0; --i) r = fmaf(r, x, c[i]);
    f0v = r;
#if POL_POLY
    const float* q = fp + NPANEL*stride + 2 + pi*(PDEG + 1);
    float t = q[PDEG];
    #pragma unroll
    for (int i = PDEG - 1; i >= 0; --i) t = fmaf(t, x, q[i]);
    polv = t;
#else
    polv = 0.0f;
#endif
}

// Panel polynomials at an already-mapped variable x (PANEL_CHUNK): the panel
// and the affine map were fixed once per (chunk, pixel) in the prologue.
__device__ __forceinline__ void poly_pair_at(float x,
                                             const float* __restrict__ c,
                                             const float* __restrict__ q,
                                             float& f0v, float& polv)
{
    float r = c[FDEG];
    #pragma unroll
    for (int i = FDEG - 1; i >= 0; --i) r = fmaf(r, x, c[i]);
    f0v = r;
#if POL_POLY
    float t = q[PDEG];
    #pragma unroll
    for (int i = PDEG - 1; i >= 0; --i) t = fmaf(t, x, q[i]);
    polv = t;
#else
    polv = 0.0f;
#endif
}

// sum_{n=1..NSER} C_n t^n  for sqrt(1+t)-1.  The leading 0.5f*t is exact
// (multiplying by 1/2 only decrements the exponent); a Horner form would
// round an intermediate near 0.5 and measures ~10x worse here.
__device__ __forceinline__ float sqrt1pm1(float t)
{
    float coeff = 0.5f, tk = t, poly = 0.5f * t;
    #pragma unroll
    for (int n = 2; n <= NSER; ++n) {
        float nf = (float)n;
        coeff = coeff * ((0.5f - (nf - 1.0f)) / nf);
        tk = tk * t;
        poly = fmaf(coeff, tk, poly);
    }
    return poly;
}
"""

_KERNEL = r"""
extern "C" __global__ void mosaic_fast(
    const int    nAtoms,
    const float  k_global,
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    const float2* __restrict__ amp_in,
    const float* __restrict__ fpoly,     // panelled f0 coefficients
    const float  anom_x,                 // f'            (species constant)
    const float  anom_y,                 // -f''          (species constant)
    const float  f0_zero,                // f0(0)        (species constant)
    const float  rE,
    const float  pol_rate,
    const float* __restrict__ xc,
    const float* __restrict__ yc,
    const float* __restrict__ zc,
    const float2* __restrict__ phasor,   // exp(i k R0) per pixel (PHASOR_FP64)
    float2* __restrict__ out,
    const int    Ny,
    const int    Nz,
    const float* __restrict__ chunk_org,
    const int    chunks_per_slice,       // blockIdx.z selects an atom slice
    const float  pol_deg,                // degree of linear polarization (POL_VEC)
    const float  pol_ex, const float pol_ey, const float pol_ez)  // its unit vector
{
    __shared__ float4 s_pos[CHUNK];
    __shared__ float2 s_amp[CHUNK];

    // A small detector leaves the card idle: one thread per pixel means a
    // point-detector rocking step over 2.5e8 atoms ran on a single thread.
    // The atom range is therefore sliced across gridDim.z, every slice
    // writing its own partial field at out + z * Ny * Nz, and the host sums
    // the slices.
    const int nch_all = (nAtoms + CHUNK - 1) / CHUNK;
    const int c_lo = blockIdx.z * chunks_per_slice;
    const int c_hi = min(nch_all, c_lo + chunks_per_slice);
    if (c_lo >= c_hi) return;                 // whole block: no barrier issue
    out += (size_t)blockIdx.z * (size_t)Ny * (size_t)Nz;

    const int ix  = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int ystride = gridDim.y * blockDim.y;

    int   pidx[PIX];
    bool  vp[PIX];
    float tx[PIX], ty[PIX], tz[PIX], sbv[PIX], cbv[PIX];
#if REMOVE_FWD
    float dvcut[PIX];
#endif
    // Per-pixel accumulator across chunks.  ACC_MODE 0: plain fp32 (one
    // rounding per chunk fold, random-walking as sqrt(n_chunks));
    // 1: Kahan-compensated fp32 (two extra registers per pixel);
    // 2: fp64.
#if ACC_MODE == 2
    double2 acc[PIX];
#else
    float2 acc[PIX];
  #if ACC_MODE == 1
    float2 accc[PIX];
  #endif
#endif

    #pragma unroll
    for (int p = 0; p < PIX; ++p) {
        const int iy = iy0 + p * ystride;
        vp[p]   = (ix < Ny && iy < Nz);
        pidx[p] = vp[p] ? (iy * Ny + ix) : 0;
        tx[p] = xc[pidx[p]]; ty[p] = yc[pidx[p]]; tz[p] = zc[pidx[p]];
        const float R0 = sqrtf(fmaf(tz[p],tz[p], fmaf(ty[p],ty[p], tx[p]*tx[p])));
#if PHASOR_FP64
        // exp(i k R0), evaluated per pixel in double by pixel_phasor().
        // fp32 R0 has a 7 nm ulp at 0.1 m, worth 0.58 rad of absolute
        // per-pixel phase.  Evaluated outside this kernel to keep the atom
        // loop fp32-only: inlined doubles cost 8 registers and a spill, an
        // out-of-line call a stack frame indistinguishable from a spill.
        { const float2 e = phasor[pidx[p]]; cbv[p] = e.x; sbv[p] = e.y; }
#else
        sincos_k(k_global, R0, sbv[p], cbv[p]);      // fp32 R0 form
#endif
#if ACC_MODE == 2
        acc[p] = make_double2(0.0, 0.0);
#else
        acc[p] = make_float2(0.0f, 0.0f);
  #if ACC_MODE == 1
        accc[p] = make_float2(0.0f, 0.0f);
  #endif
#endif
#if REMOVE_FWD
        // Q < Q_cut  <=>  dotv > 1 - Q_cut^2/(2 k^2).  Q_cut is the diagonal
        // half-width of the pixel in Q, from both neighbours, exactly as the
        // general kernel computes it.  Padding threads (pidx 0) skip it: their
        // neighbours pidx - 1 and pidx - Ny lie before the pixel arrays.
        dvcut[p] = 1.0f;
        if (vp[p]) {
            const int iy_ = iy;
            const int nr = (ix + 1 < Ny) ? (pidx[p] + 1)
                                         : ((ix > 0) ? (pidx[p] - 1) : pidx[p]);
            const int nu = (iy_ + 1 < Nz) ? (pidx[p] + Ny)
                                          : ((iy_ > 0) ? (pidx[p] - Ny) : pidx[p]);
            const float iR0 = (R0 > 0.0f) ? (1.0f / R0) : 0.0f;
            const float ux = tx[p]*iR0, uy = ty[p]*iR0, uz = tz[p]*iR0;
            float Qx = 0.0f, Qy = 0.0f;
            {
                const float rx = xc[nr], ry = yc[nr], rz = zc[nr];
                const float Rr = sqrtf(fmaf(rz,rz, fmaf(ry,ry, rx*rx)));
                const float ir = (Rr > 0.0f) ? (1.0f / Rr) : 0.0f;
                float cd = fmaf(uz, rz*ir, fmaf(uy, ry*ir, ux*rx*ir));
                cd = fminf(1.0f, fmaxf(-1.0f, cd));
                Qx = k_global * sqrtf(fmaxf(0.0f, 2.0f*(1.0f - cd)));
            }
            {
                const float rx = xc[nu], ry = yc[nu], rz = zc[nu];
                const float Rr = sqrtf(fmaf(rz,rz, fmaf(ry,ry, rx*rx)));
                const float ir = (Rr > 0.0f) ? (1.0f / Rr) : 0.0f;
                float cd = fmaf(uz, rz*ir, fmaf(uy, ry*ir, ux*rx*ir));
                cd = fminf(1.0f, fmaxf(-1.0f, cd));
                Qy = k_global * sqrtf(fmaxf(0.0f, 2.0f*(1.0f - cd)));
            }
            const float Qc = sqrtf(0.25f*Qx*Qx + 0.25f*Qy*Qy);
            dvcut[p] = (k_global > 0.0f)
                     ? (1.0f - (Qc*Qc) / (2.0f*k_global*k_global)) : 1.0f;
        }
#endif
    }

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthr = blockDim.x * blockDim.y;

    for (int ci = c_lo; ci < c_hi; ++ci) {
        const int base = ci * CHUNK;
        for (int t = tid; t < CHUNK; t += nthr) {
            const int a = base + t;               // list is padded to a whole
            const float x = px[a], y = py[a], z = pz[a];   // number of chunks
            s_pos[t] = make_float4(x, y, z, fmaf(z,z, fmaf(y,y, x*x)));
            s_amp[t] = amp_in[a];
        }
        __syncthreads();

        float R0p[PIX], iR0p[PIX], upx[PIX], upy[PIX], upz[PIX];
        float s0[PIX], c0[PIX];
        float2 csum[PIX];
#if POL_VEC
        float cux[PIX], cuy[PIX], cuz[PIX];   // e x (pixel - chunk origin) / R0p
#endif
#if PANEL_CHUNK
        int   pc0[PIX], pc1[PIX];       // coefficient offsets of the panel
        float pa[PIX], pb[PIX];         // x = fma(dotv, pa, pb) inside it
#endif
#if FACTOR
        float sx0[PIX], sy0[PIX], sc0[PIX];   // f, sqrt(P) at the chunk origin
#endif
#if USE_ORIGIN
        const float ox = chunk_org[ci*3+0];
        const float oy = chunk_org[ci*3+1];
        const float oz = chunk_org[ci*3+2];
#endif
        #pragma unroll
        for (int p = 0; p < PIX; ++p) {
            csum[p] = make_float2(0.0f, 0.0f);
#if USE_ORIGIN
            // Resolve everything of magnitude |r0| once per (chunk, pixel) in
            // double-float, so the atom loop only ever rounds quantities of
            // magnitude |d|.  dR uses the exact algebraic form; a truncated
            // series is not enough, since the O(|r0|^3/R0^2) term is worth
            // ~0.07 rad at |r0| = 30 um.
            float tt_h, tt_l; df_dot3(tx[p],ty[p],tz[p], tx[p],ty[p],tz[p], tt_h, tt_l);
            const float R0h = sqrtf(tt_h), iR0h = 1.0f / R0h;
            const float R0l = (fmaf(-R0h,R0h,tt_h) + tt_l) * (0.5f*iR0h);
            float td_h, td_l; df_dot3(tx[p],ty[p],tz[p], ox,oy,oz, td_h, td_l);
            float oo_h, oo_l; df_dot3(ox,oy,oz, ox,oy,oz, oo_h, oo_l);
            float s_, e_;
            two_sum(tt_h, -2.0f*td_h, s_, e_);
            const float a_h = s_, a_l = e_ + (tt_l - 2.0f*td_l);
            two_sum(a_h, oo_h, s_, e_);
            const float w2h = s_, w2l = (e_ + a_l) + oo_l;
            const float Rph = sqrtf(w2h), iRph = 1.0f / Rph;
            const float Rpl = (fmaf(-Rph,Rph,w2h) + w2l) * (0.5f*iRph);
            two_sum(oo_h, -2.0f*td_h, s_, e_);
            const float nh = s_, nl = e_ + (oo_l - 2.0f*td_l);
            two_sum(Rph, R0h, s_, e_);
            const float dh = s_, dl = (e_ + Rpl) + R0l;
            const float idn = 1.0f / dh;
            const float dR_h = nh * idn;
            const float dR_l = (fmaf(-dR_h,dh,nh) + (nl - dR_h*dl)) * idn;
            float ph_h, ph_e; two_sum(ox, dR_h, ph_h, ph_e);
            sincos_k_dd(k_global, ph_h, ph_e + dR_l, s0[p], c0[p]);
            R0p[p] = Rph; iR0p[p] = iRph;
            upx[p] = (tx[p]-ox)*iRph; upy[p] = (ty[p]-oy)*iRph; upz[p] = (tz[p]-oz)*iRph;
#else
            const float R0h = sqrtf(fmaf(tz[p],tz[p], fmaf(ty[p],ty[p], tx[p]*tx[p])));
            const float iR0h = 1.0f / R0h;
            R0p[p] = R0h; iR0p[p] = iR0h;
            upx[p] = tx[p]*iR0h; upy[p] = ty[p]*iR0h; upz[p] = tz[p]*iR0h;
            s0[p] = 0.0f; c0[p] = 1.0f;
#endif
#if POL_VEC
            cux[p] = pol_ey*upz[p] - pol_ez*upy[p];
            cuy[p] = pol_ez*upx[p] - pol_ex*upz[p];
            cuz[p] = pol_ex*upy[p] - pol_ey*upx[p];
#endif
#if PANEL_CHUNK
            {   // Every atom of this chunk lands in the panel of the chunk
                // origin's direction cosine upx: the host enables this only
                // when the chunk's dotv excursion is < 0.1 of a panel width.
                const int stride = FDEG + 1;
  #if NPANEL > 1
                const float lo = fpoly[NPANEL*stride], inv = fpoly[NPANEL*stride + 1];
                int pi = (int)((upx[p] - lo) * inv);
                pi = pi < 0 ? 0 : (pi > NPANEL-1 ? NPANEL-1 : pi);
                pc0[p] = pi * stride;
                pc1[p] = NPANEL*stride + 2 + pi*(PDEG + 1);
                pa[p] = 2.0f * inv;
                pb[p] = -(2.0f * inv * lo + 2.0f * (float)pi + 1.0f);
  #else
                const float c = fpoly[stride], inv = fpoly[stride + 1];
                pc0[p] = 0; pc1[p] = NPANEL*stride + 2;
                pa[p] = inv; pb[p] = -c * inv;
  #endif
            }
#endif
#if FACTOR
            {   // f0, anomalous and sqrt(P) once per (chunk, pixel).  The host
                // enables this only where their change across the chunk,
                // 2 rad/R0 x |d ln(f sqrt P)/d dotv|, is below the fit tolerance.
                float f0v0, polv0;
                poly_pair(upx[p], fpoly, f0v0, polv0);
  #if FUSED
                sx0[p] = f0v0; sy0[p] = polv0; sc0[p] = 1.0f;
  #else
                sx0[p] = f0v0 + anom_x; sy0[p] = anom_y;
    #if REMOVE_FWD
                if (upx[p] > dvcut[p]) { sx0[p] -= (f0_zero + anom_x); sy0[p] -= anom_y; }
    #endif
    #if POLARIZE
      #if POL_POLY
                sc0[p] = polv0;
      #elif POL_VEC
                sc0[p] = sqrtf(fminf(1.0f, fmaxf(0.0f,
                          fmaf(0.5f*(1.0f - pol_deg), 1.0f + upx[p]*upx[p],
                               pol_deg*fmaf(cuz[p],cuz[p], fmaf(cuy[p],cuy[p], cux[p]*cux[p]))))));
      #else
                sc0[p] = sqrtf(fminf(1.0f, fmaxf(0.0f,
                          fmaf(1.0f - pol_rate, upx[p]*upx[p], pol_rate))));
      #endif
    #else
                sc0[p] = 1.0f;
    #endif
  #endif
            }
#endif
        }

        #pragma unroll UNROLL
        for (int j = 0; j < CHUNK; ++j) {
            const float4 P  = s_pos[j];     // one LDS.128 shared by all PIX
            const float2 Eg = s_amp[j];     // one LDS.64  shared by all PIX
#if POL_VEC
            // e x d for this atom, shared by all PIX
            const float cdx = pol_ey*P.z - pol_ez*P.y;
            const float cdy = pol_ez*P.x - pol_ex*P.z;
            const float cdz = pol_ex*P.y - pol_ey*P.x;
#endif
            #pragma unroll
            for (int p = 0; p < PIX; ++p) {
                const float sp   = fmaf(upz[p],P.z, fmaf(upy[p],P.y, upx[p]*P.x));
                const float tv   = fmaf(P.w, iR0p[p]*iR0p[p], -2.0f*sp*iR0p[p]);
                const float poly = sqrt1pm1(tv);
                // r_det = R0p(1+poly), so dotv follows from poly: no distance,
                // no rsqrtf, no divide.  Residual O(poly^2) ~ 1e-14.
                const float e_   = fmaf(-P.x, iR0p[p], upx[p]);
                // 1/(1+poly) - 1, to DOTV_ORDER.  Shared by dotv = e_/(1+poly)
                // and the spherical decay R0p/r_det = 1/(1+poly); second order
                // is one FMA for the pair.  Order picked host-side from
                // max|poly| = (chunk or sample radius)/R0_min.
#if DOTV_ORDER >= 3
                // Exact form.  Extreme near field (poly ~ 0.1-0.3, R0 within
                // ~10 sample radii): second order gives 3x the phase error.
                const float ip_  = 1.0f / (1.0f + poly) - 1.0f;
#elif DOTV_ORDER >= 2
                const float ip_  = fmaf(poly, poly, -poly);
#else
                const float ip_  = -poly;
#endif
#if FACTOR
                const float sx = sx0[p], sy = sy0[p], sc = sc0[p];
#else
                const float dotv = fmaf(ip_, e_, e_);

                float f0v, polv;
  #if PANEL_CHUNK
                poly_pair_at(fmaf(dotv, pa[p], pb[p]), fpoly + pc0[p],
                             fpoly + pc1[p], f0v, polv);
  #else
                poly_pair(dotv, fpoly, f0v, polv);
  #endif
  #if FUSED
                // Re and Im of (f0 + f' + i f'') sqrt(P), two fitted polynomials
                float sx = f0v, sy = polv;
  #else
                float sx = f0v + anom_x;
                float sy = anom_y;
  #endif
  #if REMOVE_FWD
                if (dotv > dvcut[p]) { sx -= (f0_zero + anom_x); sy -= anom_y; }
  #endif
  #if FUSED
                const float sc = 1.0f;
  #elif POLARIZE
                // sqrt(P): from the fitted polynomial, or per atom-pixel for
                // a polarized beam (POL_VEC)
    #if POL_POLY
                const float sc = polv;
    #elif POL_VEC
                // P = (1-p)(1+dotv^2)/2 + p(1-(e.r)^2), with 1-(e.r)^2 as
                // |e x r|^2 so nothing cancels when e.r is close to 1:
                // e x (T-o-d)/r_det = (e x (T-o)/R0p - (e x d)/R0p) / (1+poly)
                const float vx = fmaf(-cdx, iR0p[p], cux[p]);
                const float vy = fmaf(-cdy, iR0p[p], cuy[p]);
                const float vz = fmaf(-cdz, iR0p[p], cuz[p]);
                const float g1 = 1.0f + ip_;
                const float s2 = fmaf(vz, vz, fmaf(vy, vy, vx*vx)) * (g1*g1);
                const float Pf = fminf(1.0f, fmaxf(0.0f,
                                   fmaf(0.5f*(1.0f - pol_deg), 1.0f + dotv*dotv,
                                        pol_deg*s2)));
                const float sc = sqrtf(Pf);
    #else
                const float Pf = fminf(1.0f, fmaxf(0.0f,
                                   fmaf(1.0f - pol_rate, dotv*dotv, pol_rate)));
                const float sc = sqrtf(Pf);
    #endif
  #else
                const float sc = 1.0f;
  #endif
#endif
#if DECAY
                const float w = (1.0f + ip_) * sc;
#else
                const float w = sc;
#endif
                float sr, cr;
                sincos_k(k_global, fmaf(R0p[p], poly, P.x), sr, cr);
                const float rp = Eg.x*sx - Eg.y*sy;
                const float ip = Eg.x*sy + Eg.y*sx;
                csum[p].x += (rp*cr - ip*sr) * w;
                csum[p].y += (rp*sr + ip*cr) * w;
            }
        }
        #pragma unroll
        for (int p = 0; p < PIX; ++p) {
            const float fx = csum[p].x*c0[p] - csum[p].y*s0[p];
            const float fy = csum[p].x*s0[p] + csum[p].y*c0[p];
#if ACC_MODE == 2
            acc[p].x += (double)fx;
            acc[p].y += (double)fy;
#elif ACC_MODE == 1
            // Kahan: carry the rounding error of each fold into the next
            {
                const float yx = fx - accc[p].x;
                const float tx_ = acc[p].x + yx;
                accc[p].x = (tx_ - acc[p].x) - yx;
                acc[p].x = tx_;
                const float yy = fy - accc[p].y;
                const float ty_ = acc[p].y + yy;
                accc[p].y = (ty_ - acc[p].y) - yy;
                acc[p].y = ty_;
            }
#else
            acc[p].x += fx;
            acc[p].y += fy;
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int p = 0; p < PIX; ++p) {
        if (vp[p]) {
#if ACC_MODE == 2
            const float ax = (float)acc[p].x, ay = (float)acc[p].y;
#else
            const float ax = acc[p].x, ay = acc[p].y;
#endif
            const float rr = ax*cbv[p] - ay*sbv[p];
            const float ii = ax*sbv[p] + ay*cbv[p];
            out[pidx[p]].x += rr * rE;
            out[pidx[p]].y += ii * rE;
        }
    }
}
"""


# ---------------------------------------------------------------- capability

def applicable(m_beams=1, analyser_kind=0, use_series=True):
    """Report whether the fast path can represent this problem exactly.

    Returns:
        tuple: (ok (bool), reason (str)).  On False the caller must use
        ``beam.build_interaction_kernel``.
    """
    if cp is None:
        return False, "cupy unavailable"
    if int(m_beams) != 1:
        return False, "multi-beam (M>1) dynamical path not specialised"
    if int(analyser_kind) != 0:
        # The acceptance test is a hard threshold in the ray direction, so it
        # needs the explicit geometry the fast path removes.  It is also not
        # reproducible under arithmetic changes.
        return False, "analyser enabled"
    if not use_series:
        return False, "exact (non-series) phase mode"
    return True, ""


# ---------------------------------------------------------- adaptive settings

#: Panel count cap.  Per-atom-pixel cost is flat in the count; only the
#: coefficient table grows (8 panels = 74 floats, 128 = 1154).  The cap is
#: set by L1 residency of that table.  Fit error at Si, 30 keV, full shell:
#: 3.5e-2 at 8 panels, 2e-7 at 128.
MAX_PANELS = 128


def fit_f0(wk_params, dotv_lo, dotv_hi, k, tol=1e-7, deg=8,
           max_panels=MAX_PANELS):
    """Panelled Chebyshev fit of f0(dotv), refined until it meets ``tol``.

    The caller must check the returned error against ``tol``.  When
    ``max_panels`` cannot reach it the best fit is returned, not an
    exception; :func:`dispatch` declines on that.

    Returns:
        tuple: (coeffs float32 (npanel*(deg+1) + 2,), npanel, achieved error).
    """
    p = np.asarray(wk_params, dtype=np.float64)
    if dotv_hi - dotv_lo < 1e-12:
        dotv_lo, dotv_hi = dotv_lo - 1e-6, dotv_hi + 1e-6

    def f0(d):
        Q = k * np.sqrt(np.maximum(0.0, 2.0 * (1.0 - d)))
        s2 = (0.25e-10 / np.pi * Q) ** 2
        return p[_WK_C] + sum(p[i] * np.exp(-p[6 + i] * s2) for i in range(5))

    npanel = 1
    while True:
        edges = np.linspace(dotv_lo, dotv_hi, npanel + 1)
        coeffs, worst = [], 0.0
        for i in range(npanel):
            g = np.linspace(edges[i], edges[i + 1], 2000)
            y = f0(g)
            ctr = 0.5 * (edges[i] + edges[i + 1])
            inv = 2.0 / (edges[i + 1] - edges[i])
            c = np.polynomial.chebyshev.chebfit((g - ctr) * inv, y, deg)
            pw = np.polynomial.chebyshev.cheb2poly(c)
            pw = np.pad(pw, (0, max(0, deg + 1 - len(pw))))[:deg + 1]
            err = np.abs(np.polynomial.polynomial.polyval((g - ctr) * inv, pw)
                         - y).max() / max(np.abs(y).max(), 1e-30)
            worst = max(worst, float(err))
            coeffs.append(pw)
        if worst <= tol or npanel >= max_panels:
            break
        npanel *= 2
    # Trailer, matched to the two kernel paths.  Each panel is fitted in the
    # Chebyshev variable on [-1, 1], so the single-panel path -- which skips
    # panel selection -- needs the centre and the inverse HALF-span, while the
    # panelled path needs the lower edge and the inverse panel width.
    if npanel == 1:
        trailer = [0.5 * (dotv_lo + dotv_hi), 2.0 / (dotv_hi - dotv_lo)]
    else:
        trailer = [dotv_lo, npanel / (dotv_hi - dotv_lo)]
    out = np.concatenate([np.concatenate(coeffs), np.array(trailer)])
    return out.astype(np.float32), npanel, worst


def fit_pol(rate, dotv_lo, dotv_hi, npanel, tol=1e-7, deg=6):
    """Chebyshev fit of sqrt(P(dotv)) on the panel grid the f0 fit chose.

    P = rate + (1 - rate) dotv^2.  Analytic on [-1, 1] for rate > 0.  As rate
    goes to zero it approaches |dotv|, whose corner no polynomial can follow;
    the caller keeps the exact path when the fit cannot meet tol.

    Returns:
        tuple: (coeffs float32 (npanel * (deg + 1),), achieved max abs error),
        or (None, error) if the fit does not reach ``tol``.
    """
    edges = np.linspace(dotv_lo, dotv_hi, npanel + 1)
    coeffs, worst = [], 0.0
    for i in range(npanel):
        g = np.linspace(edges[i], edges[i + 1], 4000)
        y = np.sqrt(np.clip(rate + (1.0 - rate) * g * g, 0.0, 1.0))
        ctr = 0.5 * (edges[i] + edges[i + 1])
        inv = 2.0 / (edges[i + 1] - edges[i])
        c = np.polynomial.chebyshev.chebfit((g - ctr) * inv, y, deg)
        pw = np.polynomial.chebyshev.cheb2poly(c)
        pw = np.pad(pw, (0, max(0, deg + 1 - len(pw))))[:deg + 1]
        worst = max(worst, float(np.abs(
            np.polynomial.polynomial.polyval((g - ctr) * inv, pw) - y).max()))
        coeffs.append(pw)
    if worst > tol:
        return None, worst
    return np.concatenate(coeffs).astype(np.float32), worst


def fit_interval(dotv_lo, dotv_hi, sample_radius_m, R0_min):
    """The dotv interval the f0 and sqrt(P) fits must cover.

    The fit variable is the direction cosine of the SCATTERED ray, which
    departs from the pixel direction cosine by up to ~radius/R0_min.  A
    degree-8 polynomial diverges quickly outside the interval it was fitted
    on, so the detector's span is widened by three times that.
    """
    pad = max(1e-6, 3.0 * sample_radius_m / max(R0_min, 1e-30))
    return max(-1.0, dotv_lo - pad), min(1.0, dotv_hi + pad)


def check_f0_fit(wk_rows, dotv_lo, dotv_hi, k, tol_f0=1e-7):
    """Can every species be fitted to tolerance over this interval?

    Meant for the caller that streams a sample through several dispatch
    calls: a species that only appears in a LATER sub-chunk must not be able
    to decline after earlier sub-chunks have been accumulated.

    Returns:
        tuple: (ok (bool), worst relative error, panels needed).
    """
    worst, panels = 0.0, 1
    for row in np.atleast_2d(np.asarray(wk_rows, dtype=np.float64)):
        _c, npan, err = fit_f0(row, dotv_lo, dotv_hi, k, tol=tol_f0)
        worst, panels = max(worst, float(err)), max(panels, int(npan))
    return bool(worst <= tol_f0), worst, panels


#: Series term cap.  9 terms cover far-field and Fresnel.  At R0 within ~10
#: sample radii (t ~ 0.3) the order-9 bound is 4e-4 rad against a measured
#: 1e-5, so more terms are needed there.  Each term costs two FMAs per
#: atom-pixel and is compiled in only for that regime.
SERIES_NMAX = 24


def series_order(chunk_radius_m, R0_min, tol_rad, k, nmax=SERIES_NMAX):
    """Smallest series order whose truncation error stays under ``tol_rad``.

    The argument is t ~ 2 |d| / R0; per-chunk origins keep it small.  Returns
    (nmax, err) with err above tol_rad when no order reaches it.  The caller
    must test for that and decline, as :func:`dispatch` does.
    """
    t = 2.0 * chunk_radius_m / max(R0_min, 1e-30)
    coeff, err = 0.5, None
    for n in range(1, nmax + 1):
        coeff = 0.5 if n == 1 else coeff * ((0.5 - (n - 1)) / n)
        nxt = abs(coeff * (0.5 - n) / (n + 1)) * (t ** (n + 1))
        err = k * R0_min * nxt
        if err < tol_rad:
            return n, err
    return nmax, err


def use_local_origins(sample_half_m, R0_min):
    """Local origins help above ~1 mm camera length and hurt below it.

    Measured on diamond at 10 keV: origins are 1.5-2.6x better for
    R0 >= 1e-3 m and 3-100x worse below it.  The crossover tracks absolute
    camera length, not the geometric ratio.
    """
    return bool(R0_min >= 1e-3)


# -------------------------------------------------------------------- build

def build(cfg):
    """Compile (and cache) a kernel specialised on ``cfg``."""
    key = tuple(sorted(cfg.items()))
    k = _KERNEL_CACHE.get(key)
    if k is not None:
        return k
    defs = "\n".join(f"#define {n} {v}" for n, v in (
        ("PIX", cfg["pix"]), ("CHUNK", cfg["chunk"]), ("UNROLL", cfg["unroll"]),
        ("NSER", cfg["nser"]), ("DOTV_ORDER", cfg["dotv_order"]), ("FDEG", cfg["fdeg"]), ("NPANEL", cfg["npanel"]),
        ("POL_POLY", int(cfg["pol_poly"])), ("PDEG", cfg["pdeg"]),
        ("USE_ORIGIN", int(cfg["origin"])), ("POLARIZE", int(cfg["polarize"])),
        ("DECAY", int(cfg["decay"])),
        ("REMOVE_FWD", int(cfg["remove_fwd"])),
        ("PHASOR_FP64", int(cfg.get("phasor_fp64", True))),
        ("PANEL_CHUNK", int(cfg.get("panel_chunk", False))),
        ("FUSED", int(cfg.get("fused", False))),
        ("FACTOR", int(cfg.get("factor", False))),
        ("POL_VEC", int(cfg.get("pol_vec", False))),
        ("ACC_MODE", int(cfg.get("acc_mode", 0))),
    ))
    mod = cp.RawModule(code=defs + "\n" + _HELPERS + _KERNEL, backend="nvrtc")
    k = mod.get_function("mosaic_fast")
    _KERNEL_CACHE[key] = k
    return k


#: Autotune winners persist per (device, source, shape); the source hash
#: retires them when the kernel changes.
_KERNEL_SRC_HASH = hashlib.sha1((_HELPERS + _KERNEL).encode("utf-8")).hexdigest()[:12]


# ----------------------------------------------------------------- autotune

#: (pix, unroll, bx, by) candidates, ordered by measured merit on Ada.
#: PIX=6 and 32x32 blocks spill to local memory; unroll x PIX above ~128
#: pixel-computations per iteration exceeds the L1 instruction cache.
_TUNE_GRID = [(4, 4, 16, 32), (4, 4, 32, 16), (4, 8, 16, 32), (2, 8, 16, 32),
              (4, 4, 16, 16), (2, 4, 16, 16), (1, 8, 16, 16), (1, 4, 16, 16),
              # smaller blocks for cards whose SMs hold fewer warps than Ada
              (2, 4, 8, 16), (2, 8, 8, 16), (1, 4, 32, 8)]


#: Atoms the autotune probe carries.  Throughput is flat from ~100k atoms up,
#: so a bounded probe ranks the candidates as the full problem would, at 1/95
#: the cost (0.65 s against 62 s at 3.9M atoms).
PROBE_CHUNKS = 256


def probe_state(st, chunk):
    """A launch state truncated to the first PROBE_CHUNKS chunks."""
    n = min(int(st["n"]), PROBE_CHUNKS * chunk)
    nch = max(1, n // chunk)
    n = nch * chunk
    return dict(st, n=n, px=st["px"][:n], py=st["py"][:n], pz=st["pz"][:n],
                amp=st["amp"][:n], org=st["org"][:nch * 3])


def autotune(cfg_base, launch_fn, npix, force=False):
    """Pick (pix, unroll, block) by measuring, caching per device and shape.

    ``launch_fn(cfg, bx, by, pix)`` runs one launch of the probe, not of the
    whole problem (see :func:`probe_state`).  Each candidate is timed over
    enough launches to fill ~50 ms; a 3 ms measurement does not rank a small
    detector.  Cached on (device, detector size, accuracy-relevant config).
    """
    dev = cp.cuda.Device().id
    key = (dev, npix, cfg_base["chunk"], cfg_base["nser"], cfg_base["npanel"],
           cfg_base["dotv_order"], cfg_base["origin"], cfg_base["polarize"],
           cfg_base["pol_poly"], cfg_base["decay"],
           cfg_base["remove_fwd"], cfg_base.get("phasor_fp64", True),
           cfg_base.get("fdeg"), cfg_base.get("pdeg"),
           cfg_base.get("panel_chunk"), cfg_base.get("fused"),
           cfg_base.get("factor"), cfg_base.get("pol_vec"),
           cfg_base.get("acc_mode", 0))
    if not force and key in _TUNE_CACHE:
        return _TUNE_CACHE[key]
    key_str = "|".join(str(x) for x in key[1:]) + "|" + _KERNEL_SRC_HASH
    if not force:
        stored = hardware.tune_entry(key_str)
        if stored is not None and tuple(stored) in [tuple(c) for c in _TUNE_GRID]:
            _TUNE_CACHE[key] = tuple(stored)
            return _TUNE_CACHE[key]

    # Ramp the clocks first.  An idle 4090 sits at 210 MHz and takes seconds
    # to boost, so candidates timed on the way up get ranked by when they ran
    # rather than by how fast they are.
    warm = dict(cfg_base, pix=_TUNE_GRID[0][0], unroll=_TUNE_GRID[0][1])
    try:
        t_end = time.perf_counter() + 1.5
        while time.perf_counter() < t_end:
            for _ in range(3):
                launch_fn(warm, _TUNE_GRID[0][2], _TUNE_GRID[0][3],
                          _TUNE_GRID[0][0])
            cp.cuda.Device().synchronize()
    except Exception:
        pass

    best, best_t = _TUNE_GRID[0], 0.0
    for pix, unroll, bx, by in _TUNE_GRID:
        cfg = dict(cfg_base, pix=pix, unroll=unroll)
        try:
            kern = build(cfg)
        except Exception:
            continue
        if kern.attributes["local_size_bytes"] > 0:
            continue                                   # register spill: skip
        if bx * by > kern.attributes["max_threads_per_block"]:
            continue
        try:
            ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
            ev0.record()
            launch_fn(cfg, bx, by, pix)                # warm-up, and a
            ev1.record(); ev1.synchronize()            # first estimate
            one = max(cp.cuda.get_elapsed_time(ev0, ev1), 1e-3)
            reps = int(min(50, max(3, math.ceil(50.0 / one))))
            ev0.record()
            for _ in range(reps):
                launch_fn(cfg, bx, by, pix)
            ev1.record(); ev1.synchronize()
            dt = cp.cuda.get_elapsed_time(ev0, ev1) / reps
        except Exception:
            continue
        if dt > 0 and (1.0 / dt) > best_t:
            best_t, best = 1.0 / dt, (pix, unroll, bx, by)
    _TUNE_CACHE[key] = best
    hardware.save_tune_entry(key_str, best)
    return best


def recommended_streams(npix, pix, by, n_sm=None, bx=16):
    """How many frames to run concurrently so the device is filled.

    A single launch needs about one block per SM.  Below that, concurrent
    streams recover the full rate: 256^2 pixels goes 1.7e11 -> 6.3e11 with
    four streams, while at 512^2 they add nothing.
    """
    if cp is None:
        return 1
    if n_sm is None:
        n_sm = cp.cuda.runtime.getDeviceProperties(
            cp.cuda.Device().id)["multiProcessorCount"]
    blocks = max(1, (npix + bx - 1) // bx) * max(
        1, ((npix + by - 1) // by + pix - 1) // pix)
    return int(max(1, min(8, math.ceil(n_sm / max(blocks, 1)))))


# ------------------------------------------------------------------ planner

#: Accuracy-neutral options, each guarded here:
#:   adaptive_degree  lowest polynomial degree that meets tol_f0 (panels absorb
#:                    the width)
#:   panel_chunk      panel index once per (chunk, pixel); enabled only when
#:                    the chunk's dotv excursion is < 0.1 of a panel width
#:   fused            Re/Im of (f0 + f' + i f'') sqrt(P) as two polynomials;
#:                    falls back to the separate fits if it misses tolerance
#:   factor           f, sqrt(P) once per (chunk, pixel); enabled only where
#:                    their change across the chunk is below tol_f0
DEFAULT_OPTS = dict(adaptive_degree=True, panel_chunk=True, fused=True,
                    factor=True,
                    # per-pixel accumulator across chunks: 0 plain fp32, 1 Kahan-
                    # compensated fp32 (default since 2026-09-03: 4x lower phase
                    # error at equal speed), 2 fp64
                    acc_mode=1)


def fit_panels(fn, lo, hi, tol, deg, max_panels=MAX_PANELS, scale=None,
               npanel=None):
    """Panelled Chebyshev fit of fn(dotv) -> (coeffs, npanel, err).

    err is the max abs error over the interval divided by ``scale`` (default
    max |fn|).  With ``npanel`` given the grid is fixed rather than refined.
    """
    if hi - lo < 1e-12:
        lo, hi = lo - 1e-6, hi + 1e-6
    n = npanel or 1
    while True:
        edges = np.linspace(lo, hi, n + 1)
        coeffs, worst = [], 0.0
        for i in range(n):
            g = np.linspace(edges[i], edges[i + 1], 2000)
            y = fn(g)
            ctr = 0.5 * (edges[i] + edges[i + 1])
            inv = 2.0 / (edges[i + 1] - edges[i])
            c = np.polynomial.chebyshev.chebfit((g - ctr) * inv, y, deg)
            pw = np.polynomial.chebyshev.cheb2poly(c)
            pw = np.pad(pw, (0, max(0, deg + 1 - len(pw))))[:deg + 1]
            sc = scale if scale is not None else max(float(np.abs(y).max()), 1e-30)
            err = np.abs(np.polynomial.polynomial.polyval((g - ctr) * inv, pw) - y).max() / sc
            worst = max(worst, float(err))
            coeffs.append(pw)
        if worst <= tol or n >= max_panels or npanel:
            break
        n *= 2
    return np.concatenate(coeffs), n, worst


def _f0_fn(p, k):
    p = np.asarray(p, dtype=np.float64)

    def f0(d):
        Q = k * np.sqrt(np.maximum(0.0, 2.0 * (1.0 - d)))
        s2 = (0.25e-10 / np.pi * Q) ** 2
        return p[_WK_C] + sum(p[i] * np.exp(-p[6 + i] * s2) for i in range(5))
    return f0


def plan(wk_params, dotv_lo, dotv_hi, k, R0_min, sample_half_m,
         polarize=True, pol_rate=0.0, decay=True, remove_fwd=False,
         chunk=128, tol_rad=1e-6, tol_f0=1e-7, chunk_radius_m=None,
         phasor_fp64=True, anom=0.0j, opts=None, pol_vec=None, origin=None):
    """Derive the compile-time constants from the problem and a phase budget.

    Every cost-against-accuracy tradeoff is decided here, from the geometry
    and the requested tolerance.

    Args:
        wk_params: 11 Waasmaier-Kirfel coefficients for this launch's species.
        dotv_lo, dotv_hi (float): range of cos(scattering angle) over the
            detector, from the pixel coordinates.
        k (float): 2 pi / lambda, in 1/m.
        R0_min (float): smallest sample-to-pixel distance, in m.
        sample_half_m (float): half-extent of the sample, in m.
        chunk (int): atoms staged per block; also the local-origin block size.
        chunk_radius_m (float): largest atom offset from its chunk origin,
            measured after sorting.  Falls back to a dense-solid estimate,
            which understates it for a sparse or elongated sample.
        tol_rad (float): phase error budget for the series truncation.
        tol_f0 (float): relative error budget for the f0 fit.
        pol_rate (float): classical perpendicular fraction rho; used only
            when ``pol_vec`` is None, through :func:`polarization_from_rate`.
        pol_vec (tuple or None): (p, ex, ey, ez), the degree of linear
            polarization and its unit vector.  With p > 0 the factor
            P = (1-p)(1+cos^2 2th)/2 + p(1-(e.r)^2) depends on the transverse
            direction as well as on dotv, so it is evaluated per atom-pixel in
            the kernel and none of the dotv-only shortcuts (fused, pol
            polynomial, factorisation) apply.  With p = 0 the factor is
            (1+dotv^2)/2, a polynomial in dotv.
        phasor_fp64 (bool): evaluate the per-pixel base phasor exp(i k R0)
            in double.  The general kernel forms it from an fp32 R0, whose
            rounding is worth up to k * ulp/2 = 190 rad at 0.1 m, so the
            absolute per-pixel phase there is noise.  On by default; off
            reproduces the general kernel's convention exactly, as a
            like-for-like comparison against it requires.
        origin (bool or None): per-chunk local origins; None decides by
            :func:`use_local_origins`.

    Returns:
        tuple: (cfg dict for :func:`build`, fpoly float32 array, diagnostics).
    """
    origin = use_local_origins(sample_half_m, R0_min) if origin is None else bool(origin)
    # With local origins the series argument follows the chunk radius, not
    # the sample extent.  A 128-atom diamond chunk spans ~1 nm in a 30 um
    # sample: order 1 instead of 9.
    if not origin:
        radius = sample_half_m
    elif chunk_radius_m is not None:
        radius = float(chunk_radius_m)
    else:
        radius = (chunk ** (1 / 3.0)) * 2e-10
    nser, ser_err = series_order(radius, R0_min, tol_rad, k)
    opts = dict(DEFAULT_OPTS, **(opts or {}))
    anom = complex(anom)
    f0fn = _f0_fn(wk_params, k)
    # The polarization is always the vector form.  A bare pol_rate is the
    # classical perpendicular fraction and maps to (p, e) the way the beam
    # maps it; p = 0 (rho = 0.5) is the unpolarized factor (1 + dotv^2)/2,
    # which is what the pol_rate = 0.5 polynomial paths below evaluate.
    if pol_vec is None:
        pol_vec = polarization_from_rate(pol_rate)
    pol_vec_on = bool(polarize and float(pol_vec[0]) > 0.0)
    pol_rate = 0.5
    lo_, hi_ = ((dotv_lo, dotv_hi) if dotv_hi - dotv_lo >= 1e-12
                else (dotv_lo - 1e-6, dotv_hi + 1e-6))
    f0_degs = [2, 3, 4, 5, 6, 8] if opts["adaptive_degree"] else [8]
    pol_degs = [2, 3, 4, 6] if opts["adaptive_degree"] else [6]

    # Per-atom-pixel cost of a candidate: one FMA per polynomial term, plus
    # the panel selection whenever there is more than one panel and it cannot
    # be hoisted to the chunk prologue.  Measured: degree 2 on 4 panels with
    # per-atom selection ran 17% slower than degree 8 on one panel, so the
    # selection is worth ~15 FMA-equivalents (an F2I conversion is quarter
    # rate on Ada), and the table itself costs cache: degree 3 on 64 panels
    # measured 10% slower than degree 8 on 8 panels without hoisting, so each
    # unhoisted panel adds ~0.15.  Candidates are the lowest degree that fits
    # in one panel and the lowest degree overall; the cheaper wins.
    PANEL_SELECT_COST, PANEL_TABLE_COST = 15.0, 0.15
    excursion = 2.0 * radius / max(R0_min, 1e-30)

    def hoistable(npanel):
        return bool(opts["panel_chunk"]
                    and excursion < 0.1 * (hi_ - lo_) / max(npanel, 1))

    def cost(deg, npanel, extra=0.0):
        if npanel == 1 or hoistable(npanel):
            return deg + 1 + extra
        return deg + 1 + extra + PANEL_SELECT_COST + PANEL_TABLE_COST * npanel

    # Fused form: Re and Im of (f0 + f' + i f'') sqrt(P) as two polynomials of
    # one degree on one panel grid, both held to tol_f0 relative to max |Re|.
    # sqrt(P) has a kink at 90 deg when pol_rate = 0, so that case is excluded
    # here, as it is for the separate sqrt(P) fit.
    fused_on, fdeg, pdeg, pol_poly, pol_err = False, 8, 6, False, 0.0
    if opts["fused"] and polarize and pol_rate != 0.0 and not pol_vec_on:
        sP = lambda d: np.sqrt(np.clip(pol_rate + (1.0 - pol_rate) * d * d, 0.0, 1.0))
        re_fn = lambda d: (f0fn(d) + anom.real) * sP(d)
        im_fn = lambda d: anom.imag * sP(d)
        scale = float(np.abs(re_fn(np.linspace(lo_, hi_, 4000))).max())
        best = None
        for fdeg in f0_degs:                     # lowest degree overall
            cre, npanel, e_re = fit_panels(re_fn, lo_, hi_, tol_f0, fdeg, scale=scale)
            if e_re <= tol_f0:
                best = (cost(fdeg, npanel, fdeg + 1), fdeg, cre, npanel, e_re)
                break
        for d1 in f0_degs:                       # lowest degree on ONE panel
            c1, n1, e1 = fit_panels(re_fn, lo_, hi_, tol_f0, d1, max_panels=1, scale=scale)
            if e1 <= tol_f0:
                if best is None or cost(d1, 1, d1 + 1) < best[0]:
                    best = (cost(d1, 1, d1 + 1), d1, c1, 1, e1)
                break
        if best is not None:
            _c, fdeg, cre, npanel, e_re = best
            cim, _n, e_im = fit_panels(im_fn, lo_, hi_, tol_f0, fdeg, scale=scale,
                                       npanel=npanel)
        else:
            e_re, e_im = 1.0, 1.0
        if max(e_re, e_im) <= tol_f0:
            trailer = ([0.5 * (lo_ + hi_), 2.0 / (hi_ - lo_)] if npanel == 1
                       else [lo_, npanel / (hi_ - lo_)])
            fpoly = np.concatenate([cre, np.array(trailer), cim]).astype(np.float32)
            f0_err, pol_err, pol_poly, pdeg, fused_on = max(e_re, e_im), e_im, True, fdeg, True
    if not fused_on:
        best = None
        for fdeg in f0_degs:                     # lowest degree overall
            fp_, np_, e_ = fit_f0(wk_params, dotv_lo, dotv_hi, k, tol=tol_f0, deg=fdeg)
            if e_ <= tol_f0:
                best = (cost(fdeg, np_), fdeg, fp_, np_, e_)
                break
        for d1 in f0_degs:                       # lowest degree on ONE panel
            fp1, n1, e1 = fit_f0(wk_params, dotv_lo, dotv_hi, k, tol=tol_f0,
                                 deg=d1, max_panels=1)
            if e1 <= tol_f0:
                if best is None or cost(d1, 1) < best[0]:
                    best = (cost(d1, 1), d1, fp1, 1, e1)
                break
        if best is None:                          # nothing reaches tol: report it
            fdeg = 8
            fpoly, npanel, f0_err = fit_f0(wk_params, dotv_lo, dotv_hi, k,
                                           tol=tol_f0, deg=8)
        else:
            _c, fdeg, fpoly, npanel, f0_err = best
        # sqrt(P) rides along on the same panel grid when a polynomial can
        # carry it to tolerance, which removes one SFU op per atom-pixel.
        pdeg = 6
        if polarize and pol_rate != 0.0 and not pol_vec_on:
            pc = None
            for pdeg in pol_degs:
                pc, pol_err = fit_pol(pol_rate, dotv_lo, dotv_hi, npanel,
                                      tol=tol_f0, deg=pdeg)
                if pc is not None:
                    break
            if pc is not None:
                fpoly = np.concatenate([fpoly, pc]).astype(np.float32)
                pol_poly = True
            else:
                pdeg = 6

    # Panel per (chunk, pixel): valid while the chunk's excursion in dotv,
    # 2 rad / R0, is small against a panel.  With origins off the "chunk" is
    # the whole sample.
    panel_w = (hi_ - lo_) / max(npanel, 1)
    panel_chunk = hoistable(npanel)

    # Factorisation gate: the direction-dependent factor taken at the chunk
    # origin is wrong by (its log-slope) x (that excursion).  Allowed only
    # below the fit tolerance, so it adds no more error than the fit residual
    # already accepted.
    factor_on, factor_est = False, 0.0
    if opts["factor"] and not pol_vec_on:
        g = np.linspace(lo_, hi_, 4001)
        y = f0fn(g) + anom.real
        if polarize and pol_rate != 0.0:
            y = y * np.sqrt(np.clip(pol_rate + (1.0 - pol_rate) * g * g, 0.0, 1.0))
        elif polarize:
            y = y * np.abs(g)
        slope = float(np.abs(np.gradient(np.log(np.abs(y) + 1e-300), g)).max())
        factor_est = excursion * slope
        factor_on = factor_est < tol_f0

    # dotv = e_/(1+poly): first order leaves a relative error of poly^2,
    # second order poly^3.  Beyond ~5e-3 the exact reciprocal is used, at one
    # division per atom-pixel, which only happens in the extreme near field.
    poly_max = radius / max(R0_min, 1e-30)
    dotv_order = (1 if poly_max ** 2 < 1e-9 else
                  2 if poly_max ** 3 < 1e-7 else 3)

    cfg = dict(pix=4, chunk=int(chunk), unroll=4, nser=int(nser),
               dotv_order=int(dotv_order), fdeg=int(fdeg), npanel=int(npanel),
               pol_poly=bool(pol_poly), pdeg=int(pdeg),
               origin=bool(origin), polarize=bool(polarize),
               decay=bool(decay), remove_fwd=bool(remove_fwd),
               phasor_fp64=bool(phasor_fp64), panel_chunk=panel_chunk,
               fused=bool(fused_on), factor=bool(factor_on),
               pol_vec=bool(pol_vec_on),
               acc_mode=int(opts.get("acc_mode", 0)))
    diag = dict(series_err_rad=ser_err, f0_rel_err=f0_err, npanel=npanel,
                fdeg=fdeg, pdeg=pdeg, fused_on=fused_on, panel_chunk=panel_chunk,
                factor_on=factor_on, factor_est=factor_est,
                excursion=excursion, panel_w=panel_w,
                pol_abs_err=pol_err, pol_poly=pol_poly, pol_vec=pol_vec_on,
                poly_max=poly_max, origin=origin, chunk_radius_m=radius)
    return cfg, fpoly, diag


# ------------------------------------------------------------------ dispatch

R_E = 2.81794092e-15


def _morton_sort(pos_g):
    return beam._morton_order_gpu(pos_g)


def _chunk_origins(pos_g, chunk):
    return beam._chunk_origins_gpu(pos_g, chunk)


_PHASOR_KERNEL = None


def pixel_phasor(xc, yc, zc, k):
    """exp(i k R0) per pixel, R0 in double, as complex64 (cos, sin).

    k is the kernel's fp32 wavenumber, so this is the correctly rounded
    k * R0 the atom loop is consistent with, not a different wavelength.
    """
    global _PHASOR_KERNEL
    if _PHASOR_KERNEL is None:
        _PHASOR_KERNEL = cp.ElementwiseKernel(
            "float32 x, float32 y, float32 z, float32 k", "complex64 e",
            "double ph = (double)k * sqrt((double)x * x + (double)y * y "
            "+ (double)z * z); double s, c; sincos(ph, &s, &c); "
            "e = complex<float>((float)c, (float)s);",
            "mosaic_pixel_phasor")
    return _PHASOR_KERNEL(xc, yc, zc, np.float32(k))


def detector_extent(xg, yg, zg):
    """(R0_min, dotv_lo, dotv_hi) for a detector, from its pixel coordinates."""
    r = cp.sqrt(xg * xg + yg * yg + zg * zg)
    dv = xg / cp.maximum(r, 1e-30)
    return float(r.min()), float(dv.min()), float(dv.max())


def _stage(pos_g, amp_g, ntot, chunk, origin):
    """Z-order, local origins and zero padding for one species run.

    The Z-order permutation applies to the amplitudes as well; they are
    per-atom, and reordering positions alone pairs each atom with another
    atom's incident field.

    Returns:
        tuple: (px, py, pz, amp, org, chunk_radius_m).  The radius is measured
        from the actual offsets, so the series order sees the true extent of a
        sparse or elongated sample.
    """
    if origin:
        o = _morton_sort(pos_g)                    # None when already ordered
        if o is not None:
            pos_g = pos_g[o]
            amp_g = cp.concatenate([amp_g[:o.size][o], amp_g[o.size:]])
        off, org = _chunk_origins(pos_g, chunk)
        rad = float(cp.sqrt((off.astype(cp.float64) ** 2).sum(1)).max())
    else:
        off, org, rad = pos_g, cp.zeros((3,), cp.float32), None
    m = int(off.shape[0])
    px, py, pz = (cp.zeros((ntot,), cp.float32) for _ in range(3))
    px[:m] = off[:, 0]
    py[:m] = off[:, 1]
    pz[:m] = off[:, 2]
    nch = ntot // chunk
    g = cp.zeros((nch * 3,), cp.float32)
    g[:min(org.size, nch * 3)] = org[:nch * 3]
    return px, py, pz, amp_g, g, rad


def _partition(pos_g, amp_g, code, chunk):
    """Split into per-species runs, each padded to a whole number of chunks.

    The padding atoms carry zero amplitude, so they contribute exactly nothing
    and the kernel can drop its per-atom bounds test.
    """
    code = np.asarray(code)
    uniq = np.unique(code)
    out = []
    for s in uniq:
        if uniq.size == 1:
            gp, ga = pos_g, amp_g
        else:
            sel = cp.asarray(np.flatnonzero(code == s).astype(np.int64))
            gp, ga = pos_g[sel], amp_g[sel]
        m = int(gp.shape[0])
        ntot = ((m + chunk - 1) // chunk) * chunk
        if ntot != m:
            pad = cp.zeros((ntot,), cp.complex64)
            pad[:m] = ga
            ga = pad
        out.append((gp, ga, int(s), ntot))
    return out


def fit_block(kern, bx, by):
    """Shrink the block until registers x threads fits the SM register file.

    A configuration that compiles to more than 65536 / (bx*by) registers
    fails to launch at all; the autotuner skips such shapes, but the default
    shape and a shape tuned for one species can meet a heavier kernel for
    another.  Halving ``by`` never changes a result.
    """
    regs = int(kern.attributes["num_regs"])
    while regs * bx * by > 65536 and by > 1:
        by //= 2
    return bx, by


def _launch(cfg, st, bx, by, out, n_slices=1, chunks_per_slice=None):
    """One kernel launch.  ``out`` must hold n_slices * Ny * Nz values."""
    Ny, Nz = st["npix"]
    kern = build(cfg)
    bx, by = fit_block(kern, bx, by)
    if chunks_per_slice is None:
        chunks_per_slice = (int(st["n"]) + cfg["chunk"] - 1) // cfg["chunk"]
    pv = st.get("pol_vec") or (0.0, 0.0, 0.0, 0.0)
    args = (np.int32(st["n"]), st["k"], st["px"], st["py"], st["pz"],
            st["amp"], st["fpoly"], st["anom_x"], st["anom_y"], st["f0z"],
            np.float32(R_E), st["pol_rate"], st["xc"], st["yc"], st["zc"],
            st["phasor"], out, np.int32(Ny), np.int32(Nz), st["org"],
            np.int32(max(1, chunks_per_slice)),
            np.float32(pv[0]), np.float32(pv[1]), np.float32(pv[2]),
            np.float32(pv[3]))
    grid = ((Ny + bx - 1) // bx,
            max(1, ((Nz + by - 1) // by + cfg["pix"] - 1) // cfg["pix"]),
            int(max(1, n_slices)))
    kern(grid, (bx, by), args)
    return kern, args, grid, (bx, by)


#: Upper bound on atom slices per launch; the scratch is n_slices x npix.
MAX_SLICES = 1024


def _launch_filled(cfg, st, bx, by, out, chunk, n_sm, acc=None):
    """Launch with the atom range sliced across gridDim.z to fill the card.

    One launch occupies ceil(Ny/bx) * ceil(Nz/(by*PIX)) blocks in x-y; a
    1x1 px point detector puts the whole atom range on a single thread.  The range is split into enough slices for ~2 blocks
    per SM, each accumulating its own partial field, summed in float64 on the
    device.  Only the order of the sum changes, into shorter and better
    conditioned partial sums.
    """
    Ny, Nz = st["npix"]
    bx, by = fit_block(build(cfg), bx, by)
    blocks = ((Ny + bx - 1) // bx) * max(
        1, ((Nz + by - 1) // by + cfg["pix"] - 1) // cfg["pix"])
    nch = max(1, int(st["n"]) // chunk)
    want = (2 * n_sm + blocks - 1) // max(blocks, 1)
    ns = int(max(1, min(want, nch, MAX_SLICES)))
    if ns <= 1 and acc is None:
        hardware.timed_launch("fast", float(st["n"]) * Ny * Nz, _launch, cfg, st, bx, by, out)
        return
    per = (nch + ns - 1) // ns
    ns = (nch + per - 1) // per
    part = cp.zeros((ns, Ny * Nz), cp.complex64)
    hardware.timed_launch("fast", float(st["n"]) * Ny * Nz, _launch, cfg, st, bx, by, part,
                          n_slices=ns, chunks_per_slice=per)
    if acc is not None:
        # Launch partials meet in float64; the caller casts once per chunk,
        # so the launch partition does not change the result.
        acc += part.sum(axis=0, dtype=cp.complex128)
    else:
        out += part.sum(axis=0, dtype=cp.complex128).astype(cp.complex64)


def dispatch(pos_m_g, amp_g, species_code, wk_rows, f0z_rows, anom_rows,
             xg, yg, zg, out, Ny, Nz, k_global,
             polarization=True, pol_rate=0.0, decay=True, remove_forward=False,
             m_beams=1, analyser_kind=0, use_series=True,
             chunk=128, tol_rad=1e-6, tune=True, det_extent=None,
             tol_f0=1e-7, phasor_fp64=True, tol_decline=None, opts=None,
             pol_vec=None, acc=None, origin=None):
    """Run one interaction pass on the fast path, or decline.

    ``tol_rad`` is the budget the series order is chosen against.
    ``tol_decline`` (default: the same) is the error above which the pass is
    refused.  Production passes the user's phase tolerance as ``tol_decline``
    and keeps the tighter ``tol_rad`` for the order choice.

    Owns every staging step the fast kernel needs: species partitioning,
    Z-order sorting, per-chunk local origins, padding, coefficient fitting,
    autotuning and stream fill-out.  Takes raw per-atom data.

    Args:
        pos_m_g (cupy.ndarray): (N, 3) float32 ABSOLUTE positions in metres.
            Not offsets: the local origins are applied here.
        amp_g (cupy.ndarray): (N,) complex64 incident amplitude per atom.
        species_code (numpy.ndarray): (N,) int index into the tables below.
        wk_rows (numpy.ndarray): (S, 11) Waasmaier-Kirfel coefficients.
        f0z_rows (numpy.ndarray): (S,) f0 at Q = 0, per species.
        anom_rows (numpy.ndarray): (S,) complex anomalous term, per species.
        out (cupy.ndarray): (Ny * Nz,) complex64, accumulated into.
        det_extent (tuple): optional cached (R0_min, dotv_lo, dotv_hi).
        pol_vec (tuple or None): (p, ex, ey, ez) polarization state; see
            :func:`plan`.  None derives it from ``pol_rate``.
        origin (bool or None): per-chunk local origins; None decides by
            :func:`use_local_origins`.

    Returns:
        bool: True if the pass ran here.  False means nothing was written and
        the caller must run the general kernel instead.  Beyond the
        :func:`applicable` conditions, this happens when the form-factor fit
        cannot reach ``tol_f0`` over the detector (wide angles at high
        energy).  A caller streaming several sub-chunks should test
        :func:`check_f0_fit` once up front so it cannot happen mid-way.
    """
    ok, _why = applicable(m_beams, analyser_kind, use_series)
    if not ok:
        return False
    n = int(pos_m_g.shape[0])
    if n == 0:
        return True

    R0_min, dv_lo, dv_hi = (detector_extent(xg, yg, zg) if det_extent is None
                            else det_extent)
    # Sample radius as the largest atom norm, not the largest coordinate: the
    # series argument and the fit padding both scale with |r|, and the max
    # coordinate understates that by up to sqrt(3).
    half = float(cp.linalg.norm(pos_m_g, axis=1).max())
    dv_lo, dv_hi = fit_interval(dv_lo, dv_hi, half, R0_min)
    origin = use_local_origins(half, R0_min) if origin is None else bool(origin)

    n_sm = cp.cuda.runtime.getDeviceProperties(
        cp.cuda.Device().id)["multiProcessorCount"]
    phz = (pixel_phasor(xg, yg, zg, k_global) if phasor_fp64
           else cp.zeros((1,), cp.complex64))

    # Stage and plan every species before launching anything, so that a fit
    # that cannot reach tolerance declines with the output still untouched.
    runs = []
    for gpos, gamp, sid, ntot in _partition(pos_m_g, amp_g, species_code,
                                            chunk):
        px, py, pz, gamp, org, rad = _stage(gpos, gamp, ntot, chunk, origin)
        cfg, fpoly, diag = plan(
            wk_rows[sid], dv_lo, dv_hi, float(k_global), R0_min, half,
            polarize=polarization, pol_rate=pol_rate, decay=decay,
            remove_fwd=remove_forward, chunk=chunk, tol_rad=tol_rad,
            chunk_radius_m=rad, tol_f0=tol_f0, phasor_fp64=phasor_fp64,
            anom=complex(anom_rows[sid]), opts=opts, pol_vec=pol_vec, origin=origin)
        limit = tol_rad if tol_decline is None else max(tol_rad, tol_decline)
        if diag["f0_rel_err"] > tol_f0 or diag["series_err_rad"] > limit:
            return False
        pv = (tuple(float(v) for v in (pol_vec if pol_vec is not None
                                       else polarization_from_rate(pol_rate)))
              if cfg["pol_vec"] else None)
        st = dict(n=ntot, k=np.float32(k_global), px=px, py=py, pz=pz,
                  amp=gamp, org=org, fpoly=cp.asarray(fpoly),
                  anom_x=np.float32(anom_rows[sid].real),
                  anom_y=np.float32(anom_rows[sid].imag),
                  f0z=np.float32(f0z_rows[sid]),
                  xc=xg, yc=yg, zc=zg, phasor=phz, npix=(Ny, Nz),
                  pol_rate=np.float32(0.5), pol_vec=pv)
        runs.append((cfg, st))

    tuned = None
    for cfg, st in runs:
        if tuned is None:
            if tune:
                scratch = cp.zeros_like(out)
                stp = probe_state(st, chunk)
                tuned = autotune(
                    cfg, lambda c, b1, b2, p: _launch(c, stp, b1, b2, scratch),
                    Ny * Nz)
                del scratch, stp
            else:
                tuned = _TUNE_GRID[0]
        pix, unroll, bx, by = tuned
        _launch_filled(dict(cfg, pix=pix, unroll=unroll), st, bx, by, out,
                       chunk, n_sm, acc=acc)
    return True


# -----------------------------------------------------------------------------
# Fast multi-beam kernel (dynamical pass 2, any number of channels)
# -----------------------------------------------------------------------------
#
# psi(p) = r_e sum_j sum_m A_mj s_m(r_hat_jp) exp(i k (x_j + |p - r_j|)), with
# A_mj = E_m(r_j) exp(2 pi i g_m . r_j) and s_m = (f0(Q_m) + f' - i f'') sqrt(P_m),
# Q_m = |k r_hat - k_m|, the per-channel terms of the general kernel's M-channel
# sum.  Speed-ups, each a compile-time switch:
#   PREPASS  A_mj computed before the launch in float64 (else E_mj and
#            exp(2 pi i g_m . r) in the kernel, float32, per atom and thread)
#   FACTOR   s_m once per (chunk, pixel) at the chunk-origin direction, where
#            plan_multi bounds its change across the chunk below tol_factor
#            (else exact per atom-pixel: 5 exp and 2 sqrt per channel)
# plus what mosaic_fast does: per-chunk origins, the |p - r| series, one sincos
# per atom-pixel shared by all channels, register blocking (PIX), autotuning.

_MULTI_KERNEL = r"""
// sincos(2 pi g.d), g in 1/m (no 2 pi), d a small offset in m: exact products,
// reduced to one cycle before __sincosf.
__device__ __forceinline__ void sincos_2pi_gd(float gx, float gy, float gz,
                                              float dx, float dy, float dz,
                                              float& sn, float& cs)
{
    float hx, lx; two_prod(gx, dx, hx, lx);
    float hy, ly; two_prod(gy, dy, hy, ly);
    float hz, lz; two_prod(gz, dz, hz, lz);
    float s1, e1; two_sum(hx, hy, s1, e1);
    float s2, e2; two_sum(s1, hz, s2, e2);
    const float lo = ((e1 + e2) + (lx + ly)) + lz;
    const float q  = nearbyintf(s2 + lo);
    const float fr = (s2 - q) + lo;
    __sincosf(fmaf(fr, TWOPI_H, fr * TWOPI_L), &sn, &cs);
}

// (f0(Q_m) + f' - i f'') sqrt(P_m) of channel m toward the unit direction r:
// Q_m = |k r - k_m|, P_m = (1-p)(1+c_m^2)/2 + p s2, c_m = r.k_m/|k_m|,
// s2 = |e x r|^2.  Channel 0 drops f0(0) + f' - i f'' where Q_0 < qcut.
// ch[m*8]: k_m (1/m), 1/|k_m|, g_m (1/m, no 2 pi), 0.  w: Waasmaier-Kirfel.
__device__ __forceinline__ float2 chan_factor(const int m, const float rx, const float ry,
                                              const float rz, const float s2, const float k,
                                              const float* ch, const float* w,
                                              const float anom_x, const float anom_y,
                                              const float f0_zero, const float qcut,
                                              const float pol_deg)
{
    const float kmx = ch[m*8+0], kmy = ch[m*8+1], kmz = ch[m*8+2];
    const float qx = fmaf(k, rx, -kmx), qy = fmaf(k, ry, -kmy), qz = fmaf(k, rz, -kmz);
    const float Q  = sqrtf(fmaf(qz, qz, fmaf(qy, qy, qx * qx)));
    const float s  = 7.957747154594767e-12f * Q;          // Q / (4 pi) in 1/A
    const float ss = s * s;
    float f0 = w[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) f0 = fmaf(w[i], __expf(-w[6 + i] * ss), f0);
    float sx = f0 + anom_x, sy = anom_y;
#if REMOVE_FWD
    if (m == 0 && Q < qcut) { sx -= (f0_zero + anom_x); sy -= anom_y; }
#endif
#if POLARIZE
    const float cm = (kmx * rx + kmy * ry + kmz * rz) * ch[m*8+3];
    float P = fmaf(0.5f * (1.0f - pol_deg), fmaf(cm, cm, 1.0f), pol_deg * s2);
    P = fminf(1.0f, fmaxf(0.0f, P));
    const float sc = sqrtf(P);
    sx *= sc; sy *= sc;
#endif
    return make_float2(sx, sy);
}

extern "C" __global__ void mosaic_fast_multi(
    const int    nAtoms,
    const float  k_global,
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    const float2* __restrict__ amp_in,     // (nAtoms, MB): A_mj (PREPASS) or E_mj
    const float* __restrict__ chan,        // (MB, 8)
    const float* __restrict__ wk,          // 11 Waasmaier-Kirfel coefficients
    const float  anom_x,                   // f'
    const float  anom_y,                   // -f''
    const float  f0_zero,
    const float  rE,
    const float* __restrict__ xc,
    const float* __restrict__ yc,
    const float* __restrict__ zc,
    const float2* __restrict__ phasor,     // exp(i k R0) per pixel (PHASOR_FP64)
    float2* __restrict__ out,
    const int    Ny,
    const int    Nz,
    const float* __restrict__ chunk_org,
    const float2* __restrict__ chunk_lat,  // (nch, MB) exp(2 pi i g_m . r0) (PREPASS 0)
    const int    chunks_per_slice,         // blockIdx.z selects an atom slice
    const float  pol_deg,
    const float  pol_ex, const float pol_ey, const float pol_ez)
{
    __shared__ float4 s_pos[CHUNK];
    __shared__ float2 s_amp[CHUNK * MB];
    __shared__ float  s_ch[MB * 8];
    __shared__ float  s_wk[11];

    const int nch_all = (nAtoms + CHUNK - 1) / CHUNK;
    const int c_lo = blockIdx.z * chunks_per_slice;
    const int c_hi = min(nch_all, c_lo + chunks_per_slice);
    if (c_lo >= c_hi) return;                 // whole block: no barrier issue
    out += (size_t)blockIdx.z * (size_t)Ny * (size_t)Nz;

    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthr = blockDim.x * blockDim.y;
    for (int t = tid; t < MB * 8; t += nthr) s_ch[t] = chan[t];
    for (int t = tid; t < 11; t += nthr) s_wk[t] = wk[t];

    const int ix  = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int ystride = gridDim.y * blockDim.y;

    int   pidx[PIX];
    bool  vp[PIX];
    float tx[PIX], ty[PIX], tz[PIX], sbv[PIX], cbv[PIX], qcut[PIX];
#if ACC_MODE == 2
    double2 acc[PIX];
#else
    float2 acc[PIX];
  #if ACC_MODE == 1
    float2 accc[PIX];
  #endif
#endif

    #pragma unroll
    for (int p = 0; p < PIX; ++p) {
        const int iy = iy0 + p * ystride;
        vp[p]   = (ix < Ny && iy < Nz);
        pidx[p] = vp[p] ? (iy * Ny + ix) : 0;
        tx[p] = xc[pidx[p]]; ty[p] = yc[pidx[p]]; tz[p] = zc[pidx[p]];
        const float R0 = sqrtf(fmaf(tz[p],tz[p], fmaf(ty[p],ty[p], tx[p]*tx[p])));
#if PHASOR_FP64
        { const float2 e = phasor[pidx[p]]; cbv[p] = e.x; sbv[p] = e.y; }
#else
        sincos_k(k_global, R0, sbv[p], cbv[p]);
#endif
#if ACC_MODE == 2
        acc[p] = make_double2(0.0, 0.0);
#else
        acc[p] = make_float2(0.0f, 0.0f);
  #if ACC_MODE == 1
        accc[p] = make_float2(0.0f, 0.0f);
  #endif
#endif
        qcut[p] = 0.0f;
#if REMOVE_FWD
        if (vp[p]) {   // half-diagonal of the pixel in Q from both neighbours, as
            // the general kernel's Q_cut; padding threads (pidx 0) skip it, their
            // neighbours pidx - 1 and pidx - Ny lie before the pixel arrays
            const int nr = (ix + 1 < Ny) ? (pidx[p] + 1) : ((ix > 0) ? (pidx[p] - 1) : pidx[p]);
            const int nu = (iy + 1 < Nz) ? (pidx[p] + Ny) : ((iy > 0) ? (pidx[p] - Ny) : pidx[p]);
            const float iR0 = (R0 > 0.0f) ? (1.0f / R0) : 0.0f;
            const float ux = tx[p]*iR0, uy = ty[p]*iR0, uz = tz[p]*iR0;
            float Qx, Qy;
            {
                const float rx = xc[nr], ry = yc[nr], rz = zc[nr];
                const float Rr = sqrtf(fmaf(rz,rz, fmaf(ry,ry, rx*rx)));
                const float ir = (Rr > 0.0f) ? (1.0f / Rr) : 0.0f;
                float cd = fmaf(uz, rz*ir, fmaf(uy, ry*ir, ux*rx*ir));
                cd = fminf(1.0f, fmaxf(-1.0f, cd));
                Qx = k_global * sqrtf(fmaxf(0.0f, 2.0f*(1.0f - cd)));
            }
            {
                const float rx = xc[nu], ry = yc[nu], rz = zc[nu];
                const float Rr = sqrtf(fmaf(rz,rz, fmaf(ry,ry, rx*rx)));
                const float ir = (Rr > 0.0f) ? (1.0f / Rr) : 0.0f;
                float cd = fmaf(uz, rz*ir, fmaf(uy, ry*ir, ux*rx*ir));
                cd = fminf(1.0f, fmaxf(-1.0f, cd));
                Qy = k_global * sqrtf(fmaxf(0.0f, 2.0f*(1.0f - cd)));
            }
            qcut[p] = sqrtf(0.25f*Qx*Qx + 0.25f*Qy*Qy);
        }
#endif
    }
    __syncthreads();

    for (int ci = c_lo; ci < c_hi; ++ci) {
        const int base = ci * CHUNK;
        for (int t = tid; t < CHUNK; t += nthr) {
            const int a = base + t;               // list is padded to whole chunks
            const float x = px[a], y = py[a], z = pz[a];
            s_pos[t] = make_float4(x, y, z, fmaf(z,z, fmaf(y,y, x*x)));
            #pragma unroll
            for (int m = 0; m < MB; ++m) s_amp[t * MB + m] = amp_in[(size_t)a * MB + m];
        }
        __syncthreads();

        float R0p[PIX], iR0p[PIX], upx[PIX], upy[PIX], upz[PIX], s0[PIX], c0[PIX];
        float2 csum[PIX];
#if FACTOR
        float cfr[PIX][MB], cfi[PIX][MB];
#elif POLARIZE
        float cux[PIX], cuy[PIX], cuz[PIX];   // e x (pixel - chunk origin) / R0p
#endif
#if !PREPASS
        float2 lat0[MB];
        #pragma unroll
        for (int m = 0; m < MB; ++m) lat0[m] = chunk_lat[(size_t)ci * MB + m];
#endif
#if USE_ORIGIN
        const float ox = chunk_org[ci*3+0];
        const float oy = chunk_org[ci*3+1];
        const float oz = chunk_org[ci*3+2];
#endif
        #pragma unroll
        for (int p = 0; p < PIX; ++p) {
            csum[p] = make_float2(0.0f, 0.0f);
#if USE_ORIGIN
            // |r0|-sized quantities once per (chunk, pixel) in double-float,
            // exact algebraic dR (as mosaic_fast)
            float tt_h, tt_l; df_dot3(tx[p],ty[p],tz[p], tx[p],ty[p],tz[p], tt_h, tt_l);
            const float R0h = sqrtf(tt_h), iR0h = 1.0f / R0h;
            const float R0l = (fmaf(-R0h,R0h,tt_h) + tt_l) * (0.5f*iR0h);
            float td_h, td_l; df_dot3(tx[p],ty[p],tz[p], ox,oy,oz, td_h, td_l);
            float oo_h, oo_l; df_dot3(ox,oy,oz, ox,oy,oz, oo_h, oo_l);
            float s_, e_;
            two_sum(tt_h, -2.0f*td_h, s_, e_);
            const float a_h = s_, a_l = e_ + (tt_l - 2.0f*td_l);
            two_sum(a_h, oo_h, s_, e_);
            const float w2h = s_, w2l = (e_ + a_l) + oo_l;
            const float Rph = sqrtf(w2h), iRph = 1.0f / Rph;
            const float Rpl = (fmaf(-Rph,Rph,w2h) + w2l) * (0.5f*iRph);
            two_sum(oo_h, -2.0f*td_h, s_, e_);
            const float nh = s_, nl = e_ + (oo_l - 2.0f*td_l);
            two_sum(Rph, R0h, s_, e_);
            const float dh = s_, dl = (e_ + Rpl) + R0l;
            const float idn = 1.0f / dh;
            const float dR_h = nh * idn;
            const float dR_l = (fmaf(-dR_h,dh,nh) + (nl - dR_h*dl)) * idn;
            float ph_h, ph_e; two_sum(ox, dR_h, ph_h, ph_e);
            sincos_k_dd(k_global, ph_h, ph_e + dR_l, s0[p], c0[p]);
            R0p[p] = Rph; iR0p[p] = iRph;
            upx[p] = (tx[p]-ox)*iRph; upy[p] = (ty[p]-oy)*iRph; upz[p] = (tz[p]-oz)*iRph;
#else
            const float R0h = sqrtf(fmaf(tz[p],tz[p], fmaf(ty[p],ty[p], tx[p]*tx[p])));
            const float iR0h = 1.0f / R0h;
            R0p[p] = R0h; iR0p[p] = iR0h;
            upx[p] = tx[p]*iR0h; upy[p] = ty[p]*iR0h; upz[p] = tz[p]*iR0h;
            s0[p] = 0.0f; c0[p] = 1.0f;
#endif
#if FACTOR
            {   // every channel's factor at the chunk-origin direction
                float s2 = 0.0f;
  #if POLARIZE
                const float cx_ = pol_ey*upz[p] - pol_ez*upy[p];
                const float cy_ = pol_ez*upx[p] - pol_ex*upz[p];
                const float cz_ = pol_ex*upy[p] - pol_ey*upx[p];
                s2 = fmaf(cz_,cz_, fmaf(cy_,cy_, cx_*cx_));
  #endif
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float2 f = chan_factor(m, upx[p], upy[p], upz[p], s2, k_global, s_ch, s_wk,
                                                 anom_x, anom_y, f0_zero, qcut[p], pol_deg);
                    cfr[p][m] = f.x; cfi[p][m] = f.y;
                }
            }
#elif POLARIZE
            cux[p] = pol_ey*upz[p] - pol_ez*upy[p];
            cuy[p] = pol_ez*upx[p] - pol_ex*upz[p];
            cuz[p] = pol_ex*upy[p] - pol_ey*upx[p];
#endif
        }

        #pragma unroll UNROLL
        for (int j = 0; j < CHUNK; ++j) {
            const float4 P = s_pos[j];            // one LDS.128 shared by all PIX
            float2 A[MB];
            #pragma unroll
            for (int m = 0; m < MB; ++m) A[m] = s_amp[j * MB + m];
#if !PREPASS
            #pragma unroll
            for (int m = 0; m < MB; ++m) {
                float sl, cl;
                sincos_2pi_gd(s_ch[m*8+4], s_ch[m*8+5], s_ch[m*8+6], P.x, P.y, P.z, sl, cl);
                const float lr = cl * lat0[m].x - sl * lat0[m].y;
                const float li = sl * lat0[m].x + cl * lat0[m].y;
                A[m] = make_float2(A[m].x * lr - A[m].y * li, A[m].x * li + A[m].y * lr);
            }
#endif
#if !FACTOR && POLARIZE
            const float cdx = pol_ey*P.z - pol_ez*P.y;   // e x d, shared by all PIX
            const float cdy = pol_ez*P.x - pol_ex*P.z;
            const float cdz = pol_ex*P.y - pol_ey*P.x;
#endif
            #pragma unroll
            for (int p = 0; p < PIX; ++p) {
                const float sp   = fmaf(upz[p],P.z, fmaf(upy[p],P.y, upx[p]*P.x));
                const float tv   = fmaf(P.w, iR0p[p]*iR0p[p], -2.0f*sp*iR0p[p]);
                const float poly = sqrt1pm1(tv);
                // 1/(1+poly) - 1: spherical decay and, without FACTOR, the
                // atom-pixel direction (pixel - atom) / r = (up - d/R0p) / (1+poly)
#if DOTV_ORDER >= 3
                const float ip_  = 1.0f / (1.0f + poly) - 1.0f;
#elif DOTV_ORDER >= 2
                const float ip_  = fmaf(poly, poly, -poly);
#else
                const float ip_  = -poly;
#endif
                float sr, cr;
                sincos_k(k_global, fmaf(R0p[p], poly, P.x), sr, cr);
                float ar = 0.0f, ai = 0.0f;
#if FACTOR
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    ar = fmaf(A[m].x, cfr[p][m], fmaf(-A[m].y, cfi[p][m], ar));
                    ai = fmaf(A[m].x, cfi[p][m], fmaf( A[m].y, cfr[p][m], ai));
                }
#else
                const float g1 = 1.0f + ip_;
                const float rx = fmaf(-P.x, iR0p[p], upx[p]) * g1;
                const float ry = fmaf(-P.y, iR0p[p], upy[p]) * g1;
                const float rz = fmaf(-P.z, iR0p[p], upz[p]) * g1;
                float s2 = 0.0f;
  #if POLARIZE
                const float vx = fmaf(-cdx, iR0p[p], cux[p]) * g1;
                const float vy = fmaf(-cdy, iR0p[p], cuy[p]) * g1;
                const float vz = fmaf(-cdz, iR0p[p], cuz[p]) * g1;
                s2 = fmaf(vz,vz, fmaf(vy,vy, vx*vx));
  #endif
                #pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float2 f = chan_factor(m, rx, ry, rz, s2, k_global, s_ch, s_wk,
                                                 anom_x, anom_y, f0_zero, qcut[p], pol_deg);
                    ar = fmaf(A[m].x, f.x, fmaf(-A[m].y, f.y, ar));
                    ai = fmaf(A[m].x, f.y, fmaf( A[m].y, f.x, ai));
                }
#endif
#if DECAY
                const float w = 1.0f + ip_;
#else
                const float w = 1.0f;
#endif
                csum[p].x += (ar*cr - ai*sr) * w;
                csum[p].y += (ar*sr + ai*cr) * w;
            }
        }
        #pragma unroll
        for (int p = 0; p < PIX; ++p) {
            const float fx = csum[p].x*c0[p] - csum[p].y*s0[p];
            const float fy = csum[p].x*s0[p] + csum[p].y*c0[p];
#if ACC_MODE == 2
            acc[p].x += (double)fx;
            acc[p].y += (double)fy;
#elif ACC_MODE == 1
            {
                const float yx = fx - accc[p].x;
                const float tx_ = acc[p].x + yx;
                accc[p].x = (tx_ - acc[p].x) - yx;
                acc[p].x = tx_;
                const float yy = fy - accc[p].y;
                const float ty_ = acc[p].y + yy;
                accc[p].y = (ty_ - acc[p].y) - yy;
                acc[p].y = ty_;
            }
#else
            acc[p].x += fx;
            acc[p].y += fy;
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int p = 0; p < PIX; ++p) {
        if (vp[p]) {
#if ACC_MODE == 2
            const float ax = (float)acc[p].x, ay = (float)acc[p].y;
#else
            const float ax = acc[p].x, ay = acc[p].y;
#endif
            out[pidx[p]].x += (ax*cbv[p] - ay*sbv[p]) * rE;
            out[pidx[p]].y += (ax*sbv[p] + ay*cbv[p]) * rE;
        }
    }
}
"""

_MULTI_SRC_HASH = hashlib.sha1((_HELPERS + _MULTI_KERNEL).encode("utf-8")).hexdigest()[:12]

#: Defaults of the multi-beam kernel's switches (see beam.set_speedups).
MULTI_DEFAULT_OPTS = dict(factor=True, prepass=True, acc_mode=1)

#: (pix, unroll, bx, by) candidates for mosaic_fast_multi.  With FACTOR the
#: per-thread registers grow as 2 PIX MB, so small PIX suits many channels.
_TUNE_GRID_MULTI = [(4, 4, 16, 16), (2, 4, 16, 16), (1, 4, 16, 16), (4, 4, 16, 32), (2, 8, 16, 16),
                    (1, 8, 16, 16), (2, 4, 16, 32), (2, 4, 8, 16), (1, 4, 32, 8)]


def build_multi(cfg):
    """Compile (and cache per device) mosaic_fast_multi specialised on ``cfg``."""
    key = ("multi", int(cp.cuda.Device().id)) + tuple(sorted(cfg.items()))
    k = _KERNEL_CACHE.get(key)
    if k is not None:
        return k
    defs = "\n".join(f"#define {n} {v}" for n, v in (
        ("PIX", cfg["pix"]), ("CHUNK", cfg["chunk"]), ("UNROLL", cfg["unroll"]),
        ("NSER", cfg["nser"]), ("DOTV_ORDER", cfg["dotv_order"]), ("MB", cfg["mb"]),
        ("USE_ORIGIN", int(cfg["origin"])), ("POLARIZE", int(cfg["polarize"])),
        ("DECAY", int(cfg["decay"])), ("REMOVE_FWD", int(cfg["remove_fwd"])),
        ("PHASOR_FP64", int(cfg["phasor_fp64"])), ("FACTOR", int(cfg["factor"])),
        ("PREPASS", int(cfg["prepass"])), ("ACC_MODE", int(cfg["acc_mode"])),
        ("FDEG", 1), ("NPANEL", 1), ("POL_POLY", 0), ("PDEG", 1)))   # last four: unused helpers
    mod = cp.RawModule(code=defs + "\n" + _HELPERS + _MULTI_KERNEL, backend="nvrtc")
    k = mod.get_function("mosaic_fast_multi")
    _KERNEL_CACHE[key] = k
    return k


def chan_factors_np(chan, wk, anom, dirs, k, polarize, pol_vec):
    """(f0(Q_m) + f' - i f'') sqrt(P_m) per direction and channel, float64 (n, M); as chan_factor."""
    chan = np.asarray(chan, np.float64).reshape(-1, 8)
    km, ikm = chan[:, :3], chan[:, 3]
    q = k * dirs[:, None, :] - km[None, :, :]
    ss = (np.linalg.norm(q, axis=2) * 1e-10 / (4.0 * np.pi)) ** 2
    w = np.asarray(wk, np.float64)
    f = w[5] + sum(w[i] * np.exp(-w[6 + i] * ss) for i in range(5)) + complex(anom)
    if polarize:
        p, e = float(pol_vec[0]), np.asarray(pol_vec[1:], np.float64)
        cm = (dirs @ km.T) * ikm[None, :]
        s2 = np.sum(np.cross(e[None, :], dirs) ** 2, axis=1)
        f = f * np.sqrt(np.clip(0.5 * (1.0 - p) * (1.0 + cm * cm) + p * s2[:, None], 0.0, 1.0))
    return f


def factor_estimate(chan, wk, anom, dirs, k, excursion, polarize, pol_vec):
    """Largest relative change of any channel factor over a direction step ``excursion``, sampled at ``dirs``."""
    f0 = chan_factors_np(chan, wk, anom, dirs, k, polarize, pol_vec)
    worst = 0.0
    for i in range(3):
        d = dirs.copy()
        d[:, i] += excursion
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        f1 = chan_factors_np(chan, wk, anom, d, k, polarize, pol_vec)
        worst = max(worst, float(np.max(np.abs(f1 - f0) / np.maximum(np.abs(f0), 1e-30))))
    return worst


def sample_directions(xg, yg, zg, n_max=2048):
    """Unit vectors (n, 3) float64 to up to n_max pixels, evenly through the list."""
    n = int(xg.size)
    idx = cp.asarray(np.unique(np.linspace(0, n - 1, min(n, n_max)).astype(np.int64)))
    d = np.stack([cp.asnumpy(a[idx]).astype(np.float64) for a in (xg, yg, zg)], axis=1)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)


def plan_multi(chan, wk, anom, dirs, k, R0_min, radius, origin, polarize, pol_vec, decay,
               remove_fwd, chunk=128, tol_rad=1e-6, tol_factor=1e-6, phasor_fp64=True, opts=None):
    """
    Compile-time constants of mosaic_fast_multi for one species and geometry.

    Args:
        chan (M, 8): k_m (1/m), 1/|k_m|, g_m (1/m, no 2 pi), 0.
        dirs (n, 3): unit pixel directions for the factorisation estimate.
        radius (float): largest atom offset from its chunk origin (origins on)
            or from the lab origin, in m.
        opts (dict): factor, prepass, acc_mode (MULTI_DEFAULT_OPTS).

    Returns:
        tuple: (cfg for build_multi, diagnostics).  FACTOR is on only where
        factor_estimate over the chunk's direction excursion 2 radius / R0_min
        stays below tol_factor.
    """
    opts = dict(MULTI_DEFAULT_OPTS, **(opts or {}))
    nser, ser_err = series_order(radius, R0_min, tol_rad, k)
    poly_max = radius / max(R0_min, 1e-30)
    dotv_order = 1 if poly_max ** 2 < 1e-9 else (2 if poly_max ** 3 < 1e-7 else 3)
    excursion = 2.0 * radius / max(R0_min, 1e-30)
    factor_est = (factor_estimate(chan, wk, anom, dirs, k, excursion, polarize, pol_vec)
                  if opts["factor"] else float("inf"))
    factor_on = bool(opts["factor"] and factor_est < tol_factor)
    cfg = dict(pix=4, chunk=int(chunk), unroll=4, nser=int(nser), dotv_order=int(dotv_order),
               mb=int(np.asarray(chan).reshape(-1, 8).shape[0]), origin=bool(origin),
               polarize=bool(polarize), decay=bool(decay), remove_fwd=bool(remove_fwd),
               phasor_fp64=bool(phasor_fp64), factor=factor_on, prepass=bool(opts["prepass"]),
               acc_mode=int(opts["acc_mode"]))
    diag = dict(series_err_rad=ser_err, nser=int(nser), factor_est=factor_est, factor_on=factor_on,
                excursion=excursion, poly_max=poly_max, origin=bool(origin), radius_m=float(radius),
                prepass=bool(opts["prepass"]))
    return cfg, diag


def _partition_rows(pos_g, amp_rows, code, chunk):
    """Per-species runs (positions, amplitude rows, species index, padded length)."""
    code = np.asarray(code)
    uniq = np.unique(code)
    for s in uniq:
        if uniq.size == 1:
            gp, ga = pos_g, amp_rows
        else:
            sel = cp.asarray(np.flatnonzero(code == s).astype(np.int64))
            gp, ga = pos_g[sel], amp_rows[sel]
        m = int(gp.shape[0])
        yield gp, ga, int(s), ((m + chunk - 1) // chunk) * chunk


def _stage_rows(pos_g, amp_rows, ntot, chunk, origin):
    """Z-order, chunk origins and zero padding of one species run with (N, M) amplitude rows."""
    m = int(pos_g.shape[0])
    if origin:
        o = _morton_sort(pos_g)
        if o is not None:
            pos_g = pos_g[o]
            amp_rows = amp_rows[o]
        off, org = _chunk_origins(pos_g, chunk)
        rad = float(cp.sqrt((off.astype(cp.float64) ** 2).sum(1)).max())
    else:
        off, org, rad = pos_g, cp.zeros((3,), cp.float32), None
    px, py, pz = (cp.zeros((ntot,), cp.float32) for _ in range(3))
    px[:m] = off[:, 0]
    py[:m] = off[:, 1]
    pz[:m] = off[:, 2]
    amp = cp.zeros((ntot, int(amp_rows.shape[1])), cp.complex64)
    amp[:m] = amp_rows
    nch = ntot // chunk
    g = cp.zeros((nch * 3,), cp.float32)
    g[:min(int(org.size), nch * 3)] = org[:nch * 3]
    return px, py, pz, amp, g, rad


def _launch_multi(cfg, st, bx, by, out, n_slices=1, chunks_per_slice=None):
    """One mosaic_fast_multi launch; ``out`` holds n_slices * Ny * Nz values."""
    Ny, Nz = st["npix"]
    kern = build_multi(cfg)
    bx, by = fit_block(kern, bx, by)
    if chunks_per_slice is None:
        chunks_per_slice = (int(st["n"]) + cfg["chunk"] - 1) // cfg["chunk"]
    pv = st["pol"]
    args = (np.int32(st["n"]), st["k"], st["px"], st["py"], st["pz"], st["amp"], st["chan"], st["wk"],
            st["anom_x"], st["anom_y"], st["f0z"], np.float32(R_E), st["xc"], st["yc"], st["zc"],
            st["phasor"], out, np.int32(Ny), np.int32(Nz), st["org"], st["lat"],
            np.int32(max(1, chunks_per_slice)),
            np.float32(pv[0]), np.float32(pv[1]), np.float32(pv[2]), np.float32(pv[3]))
    grid = ((Ny + bx - 1) // bx,
            max(1, ((Nz + by - 1) // by + cfg["pix"] - 1) // cfg["pix"]),
            int(max(1, n_slices)))
    kern(grid, (bx, by), args)


def _launch_filled_multi(cfg, st, bx, by, out, chunk, n_sm, acc=None):
    """Launch with the atom range sliced across gridDim.z to fill the card (as _launch_filled)."""
    Ny, Nz = st["npix"]
    bx, by = fit_block(build_multi(cfg), bx, by)
    blocks = ((Ny + bx - 1) // bx) * max(1, ((Nz + by - 1) // by + cfg["pix"] - 1) // cfg["pix"])
    nch = max(1, int(st["n"]) // chunk)
    want = (2 * n_sm + blocks - 1) // max(blocks, 1)
    ns = int(max(1, min(want, nch, MAX_SLICES)))
    if ns <= 1 and acc is None:
        hardware.timed_launch("fast_multi", float(st["n"]) * Ny * Nz, _launch_multi, cfg, st, bx, by, out)
        return
    per = (nch + ns - 1) // ns
    ns = (nch + per - 1) // per
    part = cp.zeros((ns, Ny * Nz), cp.complex64)
    hardware.timed_launch("fast_multi", float(st["n"]) * Ny * Nz, _launch_multi, cfg, st, bx, by, part,
                          n_slices=ns, chunks_per_slice=per)
    if acc is not None:
        acc += part.sum(axis=0, dtype=cp.complex128)
    else:
        out += part.sum(axis=0, dtype=cp.complex128).astype(cp.complex64)


def _shape_ok_multi(cfg, pix, unroll, bx, by):
    try:
        kern = build_multi(dict(cfg, pix=pix, unroll=unroll))
    except Exception:
        return False
    return kern.attributes["local_size_bytes"] == 0 and bx * by <= kern.attributes["max_threads_per_block"]


def default_shape_multi(cfg):
    """First candidate of _TUNE_GRID_MULTI that compiles without register spills."""
    for cand in _TUNE_GRID_MULTI:
        if _shape_ok_multi(cfg, *cand):
            return cand
    return _TUNE_GRID_MULTI[2]


def autotune_multi(cfg_base, launch_fn, npix, force=False):
    """(pix, unroll, bx, by) for mosaic_fast_multi by measurement; cached per device, shape and config."""
    dev = cp.cuda.Device().id
    key = ("multi", dev, npix) + tuple(sorted((k, v) for k, v in cfg_base.items() if k not in ("pix", "unroll")))
    if not force and key in _TUNE_CACHE:
        return _TUNE_CACHE[key]
    key_str = "multi|" + "|".join(str(x) for x in key[2:]) + "|" + _MULTI_SRC_HASH
    if not force:
        stored = hardware.tune_entry(key_str)
        if stored is not None and tuple(stored) in [tuple(c) for c in _TUNE_GRID_MULTI]:
            _TUNE_CACHE[key] = tuple(stored)
            return _TUNE_CACHE[key]
    first = default_shape_multi(cfg_base)
    try:
        t_end = time.perf_counter() + 1.0               # clocks up before timing
        while time.perf_counter() < t_end:
            launch_fn(dict(cfg_base, pix=first[0], unroll=first[1]), first[2], first[3], first[0])
            cp.cuda.Device().synchronize()
    except Exception:
        pass
    best, best_t = first, 0.0
    for pix, unroll, bx, by in _TUNE_GRID_MULTI:
        if not _shape_ok_multi(cfg_base, pix, unroll, bx, by):
            continue
        cfg = dict(cfg_base, pix=pix, unroll=unroll)
        try:
            ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
            ev0.record()
            launch_fn(cfg, bx, by, pix)
            ev1.record()
            ev1.synchronize()
            one = max(cp.cuda.get_elapsed_time(ev0, ev1), 1e-3)
            reps = int(min(50, max(3, math.ceil(50.0 / one))))
            ev0.record()
            for _ in range(reps):
                launch_fn(cfg, bx, by, pix)
            ev1.record()
            ev1.synchronize()
            dt = cp.cuda.get_elapsed_time(ev0, ev1) / reps
        except Exception:
            continue
        if dt > 0 and (1.0 / dt) > best_t:
            best_t, best = 1.0 / dt, (pix, unroll, bx, by)
    _TUNE_CACHE[key] = best
    hardware.save_tune_entry(key_str, best)
    return best


def dispatch_multi(pos_m_g, amp_g, species_code, wk_rows, f0z_rows, anom_rows, chan,
                   xg, yg, zg, out, Ny, Nz, k_global, polarization=True, pol_vec=None,
                   decay=False, remove_forward=True, chunk=128, tol_rad=1e-6, tol_decline=None,
                   tol_factor=1e-6, phasor_fp64=True, origin=None, tune=True, opts=None,
                   det_extent=None, acc=None, dirs_sample=None, info=None):
    """
    One multi-beam interaction pass on mosaic_fast_multi, or decline.

    Args:
        pos_m_g (cupy.ndarray): (N, 3) float32 absolute positions in metres.
        amp_g (cupy.ndarray): (N, M) complex64 per-atom channel amplitudes:
            E_m(r_j) exp(2 pi i g_m . r_j) with opts["prepass"] (default),
            E_m(r_j) without.
        chan (array): (M, 8) k_m (1/m), 1/|k_m|, g_m (1/m, no 2 pi), 0.
        pol_vec (tuple): (p, ex, ey, ez), with polarization.
        origin (bool or None): per-chunk origins; None uses them for R0_min >= 1 mm.
        opts (dict): factor, prepass, acc_mode (MULTI_DEFAULT_OPTS).
        acc (cupy.ndarray or None): complex128 field the launches add to, else ``out``.
        info (dict or None): filled with the plan of the last species run.

    Returns:
        bool: True if the pass ran.  False (nothing written) when the
        |p - r| series cannot meet max(tol_rad, tol_decline).
    """
    n = int(pos_m_g.shape[0])
    if n == 0:
        return True
    M = int(amp_g.shape[1])
    chan = np.asarray(chan, np.float64).reshape(M, 8)
    opts = dict(MULTI_DEFAULT_OPTS, **(opts or {}))
    R0_min = float(det_extent[0]) if det_extent is not None else detector_extent(xg, yg, zg)[0]
    half = float(cp.linalg.norm(pos_m_g, axis=1).max())
    origin_on = use_local_origins(half, R0_min) if origin is None else bool(origin)
    if dirs_sample is None:
        dirs_sample = sample_directions(xg, yg, zg)
    pv = (tuple(float(v) for v in pol_vec) if (polarization and pol_vec is not None)
          else (0.0, 0.0, 1.0, 0.0))
    n_sm = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"]
    phz = (pixel_phasor(xg, yg, zg, k_global) if phasor_fp64 else cp.zeros((1,), cp.complex64))
    chan_d = cp.asarray(chan.astype(np.float32).ravel())
    runs = []
    for gpos, gamp, sid, ntot in _partition_rows(pos_m_g, amp_g, species_code, chunk):
        px, py, pz, gamp, org, rad = _stage_rows(gpos, gamp, ntot, chunk, origin_on)
        anom = complex(anom_rows[sid])
        cfg, diag = plan_multi(chan, wk_rows[sid], anom, dirs_sample, float(k_global), R0_min,
                               rad if origin_on else half, origin_on, bool(polarization), pv,
                               bool(decay), bool(remove_forward), chunk=chunk, tol_rad=tol_rad,
                               tol_factor=tol_factor, phasor_fp64=phasor_fp64, opts=opts)
        limit = tol_rad if tol_decline is None else max(tol_rad, tol_decline)
        if diag["series_err_rad"] > limit:
            return False
        if cfg["prepass"]:
            lat = cp.zeros((1,), cp.complex64)
        else:
            nch = ntot // chunk
            o = org.reshape(-1, 3)[:nch].astype(cp.float64) if origin_on else cp.zeros((nch, 3))
            lat = cp.ascontiguousarray(cp.exp(2j * np.pi * (o @ cp.asarray(chan[:, 4:7].T))).astype(cp.complex64))
        st = dict(n=ntot, k=np.float32(k_global), px=px, py=py, pz=pz,
                  amp=cp.ascontiguousarray(gamp.reshape(-1)), chan=chan_d,
                  wk=cp.asarray(np.asarray(wk_rows[sid], np.float32)),
                  anom_x=np.float32(anom.real), anom_y=np.float32(anom.imag),
                  f0z=np.float32(f0z_rows[sid]), xc=xg, yc=yg, zc=zg, phasor=phz,
                  npix=(Ny, Nz), org=org, lat=lat, pol=pv)
        runs.append((cfg, st, diag))
    for cfg, st, diag in runs:
        if tune:
            scratch = cp.zeros_like(out)
            stp = dict(st, n=min(int(st["n"]), PROBE_CHUNKS * chunk))
            stp["n"] = max(chunk, (stp["n"] // chunk) * chunk)
            shape = autotune_multi(cfg, lambda c, b1, b2, p: _launch_multi(c, stp, b1, b2, scratch), Ny * Nz)
            del scratch, stp
        else:
            shape = default_shape_multi(cfg)
        pix, unroll, bx, by = shape
        _launch_filled_multi(dict(cfg, pix=pix, unroll=unroll), st, bx, by, out, chunk, n_sm, acc=acc)
        if isinstance(info, dict):
            info.update(diag)
            info.update({"shape": [int(v) for v in shape], "mb": M})
    return True
