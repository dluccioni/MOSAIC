# -----------------------------------------------------------------------------
# Modules
# -----------------------------------------------------------------------------
import numpy as np
import os
import json
from Logging import logging
import hardware
try:
    import cupy as cp
except ImportError:
    cp = None
from cffi import FFI
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, wait, ALL_COMPLETED, FIRST_COMPLETED

# -----------------------------------------------------------------------------
# Multi-GPU Configuration (environment variables)
# -----------------------------------------------------------------------------
# Streams per GPU: None means "derive from the device" (hardware.py); the
# variable stays as an override.
SAMPLE_STREAMS_PER_GPU = int(os.environ["SAMPLE_STREAMS_PER_GPU"]) if os.environ.get("SAMPLE_STREAMS_PER_GPU") else None
SAMPLE_WRITER_THREADS = int(os.environ.get("SAMPLE_WRITER_THREADS", "3"))

# Chunk files are read back through a host cache sized by hardware.py, so the
# spare RAM of the machine holds the chunks a scan re-reads at every step.
# MOSAIC_CHUNK_CACHE=0 turns it off.
_CHUNK_CACHE = None


def _chunk_cache():
    global _CHUNK_CACHE
    if _CHUNK_CACHE is None:
        off = str(os.environ.get("MOSAIC_CHUNK_CACHE", "1")).strip().lower() in ("0", "off", "false")
        _CHUNK_CACHE = False if off else hardware.HostCache("chunks")
    return _CHUNK_CACHE or None

# Tolerance of the in-box test, in position units (angstrom). The box is
# half-open, [-tol, L - tol) per axis, so a lattice-commensurate box holds
# exactly L/a planes whichever side of the face rounding puts them on.
SAMPLE_BOX_TOL = 1.0e-3


def _get_gpu_count():
    """Return number of available CUDA GPUs, or 0 if none."""
    try:
        return cp.cuda.runtime.getDeviceCount() if cp is not None else 0
    except Exception:
        return 0


class _ChunkWriter:
    """
    Thread pool for chunk files with a bounded number of in-flight writes.

    `submit` blocks while `max_workers + 1` writes are pending, so at most that
    many buffer copies are held in host memory. A failed write is raised by the
    next `submit` or by `finish`, so a missing chunk file cannot go unnoticed.
    """

    def __init__(self, write_fn, max_workers):
        self._write_fn = write_fn
        self._workers = max(1, int(max_workers))
        self._limit = self._workers + 1
        self._pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="writer")
        self._pending = []
        self._error = None

    def _reap(self, done):
        """Drop finished futures from the pending list and re-raise their errors."""
        self._pending = [f for f in self._pending if f not in done]
        for f in done:
            exc = f.exception()
            if exc is not None:
                if self._error is None:
                    self._error = exc
                raise exc

    def submit(self, idx, pos_arr, spc_arr):
        """Queue one chunk write, waiting first if the queue is full."""
        while len(self._pending) >= self._limit:
            done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
            self._reap(done)
        self._pending.append(self._pool.submit(self._write_fn, idx, pos_arr, spc_arr))

    def finish(self):
        """Wait for every pending write, shut the pool down, and raise the first failure."""
        try:
            if self._pending:
                done, _ = wait(self._pending, return_when=ALL_COMPLETED)
                self._reap(done)
            if self._error is not None:
                raise self._error
        finally:
            self._pool.shutdown(wait=True)

    def close(self):
        """Shut the pool down without raising; for cleanup after an error."""
        self._pool.shutdown(wait=True)


class _OrderedResults:
    """
    Hand results produced by several worker threads to one consumer in index order.

    Workers call `put(idx, item)`; the consumer calls `take(idx)` for idx = 0, 1,
    ... and receives the items in that order whatever order the workers finished
    in. A worker that cannot produce its remaining indices calls `fail(indices)`,
    after which `take` returns None at the first failed index and any blocked
    workers are released. `window` bounds how far ahead of the consumer a worker
    may run, which bounds the host memory held by parked results.
    """

    def __init__(self, window):
        self._cond = threading.Condition()
        self._results = {}
        self._failed = set()
        self._next = 0
        self._window = max(1, int(window))
        self._stopped = False

    def put(self, idx, item):
        with self._cond:
            while (not self._stopped) and (idx - self._next >= self._window):
                self._cond.wait()
            if self._stopped:
                return
            self._results[idx] = item
            self._cond.notify_all()

    def fail(self, indices):
        with self._cond:
            self._failed.update(int(i) for i in indices)
            self._cond.notify_all()

    def take(self, idx):
        with self._cond:
            while (idx not in self._results) and (idx not in self._failed):
                self._cond.wait()
            if idx not in self._results:
                self._stopped = True
                self._cond.notify_all()
                return None
            item = self._results.pop(idx)
            self._next = idx + 1
            self._cond.notify_all()
            return item

    def stop(self):
        with self._cond:
            self._stopped = True
            self._results.clear()
            self._cond.notify_all()

    @property
    def stopped(self):
        """True once the consumer has given up; workers should stop producing."""
        return self._stopped

# -----------------------------------------------------------------------------
# Class
# -----------------------------------------------------------------------------
class sample(logging):
    
    # -------------------------------------------------------------------------
    # Logging configuration
    # -------------------------------------------------------------------------
    __log_top__ = (
        "generate_sample_single",
        "generate_sample_poly",
        "import_atomic_data",
        "create_sample",
        "read_sample_metadata",
        "write_sample_metadata",
        "zero_sample",
        "zero_sample_position",
        "zero_sample_rotation",
        "rotate_sample_relative",
        "translate_sample_relative",
        "plot_sample",
        "plot_sample_exterior",
        "plot_grains",
        "build_cell_list_gpu",
    )
    
    # -----------------------------------------------------------------------------
    # Functions
    # -----------------------------------------------------------------------------
    ## Initialization
    def __init__(self, directory=os.getcwd()):
        """
        Initialize core state and ensure the working directory exists.

        Compiles the CFFI intersection routine, sets default attributes for the
        sample, and guarantees that the target directory is present on disk.

        Args:
            directory (str, optional): Directory where chunk files and metadata
                will be read from and written to. Defaults to the current
                working directory.

        Note:
            Geometry and data are not created here. Use `create_sample`,
            `import_atomic_data`, or `generate_sample_single` to populate files.
        """
        super().__init__(log_name="sample")
        self.directory = directory
        self._dimensions = None
        self._offset = None
        self._rotation = None
        self._chunk_volume = None
        self._chunk_total = None 
        self._matrix = None
        self._corners = None
        self._sample_type = None
        self._grain_seeds = None
        self._grain_orientations = None
        self._grain_count = None
        self._grain_cell_bounds = None
        self._grain_candidates = None
        self._grain_regions = None

        # Temperature/displacement configuration (disabled by default)
        self.enable_temp = False
        # Record of operations that rewrote the chunk files (defects,
        # deformation), so the same operation is not applied twice.
        self._modifications = []
        # Species are stored on disk as small integer codes; this table maps a
        # code to its label and is part of the sample metadata.
        self._species_labels = []
        self._species_lock = threading.Lock()
        self.temp_params = ['gaussian', 0.25, 1, 40]

        # Thermal expansion configuration (disabled by default)
        self._thermal_expansion_enabled = False
        self._thermal_expansion_alpha = None       # Isotropic: single float (1/K)
        self._thermal_expansion_alpha_xyz = None   # Anisotropic: [αx, αy, αz] (1/K)
        self._thermal_expansion_T_ref = 300.0      # Reference temperature (K)

        # Streaming mode configuration (disabled by default)
        # When enabled, chunks are generated on-demand during simulation
        self._streaming_mode = False
        self._streaming_material = None  # Store material reference for on-demand generation
        self._streaming_flush_size = None  # flush_size for virtual chunking
        self._streaming_geom_atom_counts = None  # atom counts per geometric chunk
        self._streaming_file_chunk_ranges = None  # mapping from file chunks to geometric chunks
        self._streaming_use_gpu = False  # GPU preference from generate_sample_* call
        # Last generated file chunk, (chunk_number, positions, species), so a
        # positions load followed by a species load generates once
        self._streaming_cache = None
        self._streaming_cache_lock = threading.Lock()
        self._streaming_counts = {}      # chunk_number -> atoms, recorded as streamed chunks are generated

        # Alloy mode configuration (disabled by default)
        # When enabled, atom species are randomly assigned from a user-provided list
        self._alloy_species = None          # list of element symbols, e.g. ["Fe", "Co"]
        self._alloy_concentrations = None   # list of probabilities, e.g. [0.5, 0.5]
        self._alloy_seed = None             # root seed; streaming draws per chunk from it
        self._alloy_rng = None              # np.random.Generator for reproducibility
        self._alloy_lock = None             # threading.Lock for multi-GPU safety

        # Streaming GPU cache (None when not initialized)
        # These are uploaded to GPU once and reused across chunk generation calls
        self._streaming_gpu_seeds_cp = None       # (G, 3) CuPy array of grain seeds
        self._streaming_gpu_rotations_cp = None   # (G, 3, 3) CuPy array of rotation matrices
        self._streaming_gpu_lattice_cp = None     # Pre-uploaded lattice for get_atomic_data
        self._streaming_gpu_offset_cp = None      # Pre-uploaded offset
        self._streaming_gpu_dim_half_cp = None    # Pre-uploaded dimensions/2

        # Default file basenames for chunked outputs
        self._default_filenames = np.array([
            "atomic_positions.npy",
            "atomic_species.npy",
            "sample_metadata.npy"
        ])  # sample_metadata will be a struct

        # Compile the SAT-based intersection function once for reuse
        self._ffi_object, self._intersect_function = self.compile_parallelepipeds_intersect_batch_cffi()

        # Ensure the working directory exists
        if not os.path.isdir(self.directory):
            os.makedirs(self.directory)
            
    def create_sample(self, dimensions, offset=[0, 0, 0], chunk_volume=12500000, sample_type="single", streaming=False, sample_shape="box"):
        """
        Create an axis-aligned sample box and precompute helpers.

        Sets dimensions, offset, an identity rotation, and a diagonal matrix
        representation. Also computes the 8 sample corners centered about
        `offset` for downstream geometric operations.

        Args:
            dimensions (array-like of float): Length-3 iterable giving box
                lengths along x, y, z.
            offset (array-like of float, optional): Length-3 center offset of
                the sample in the same units as `dimensions`. Defaults to
                [0, 0, 0].
            chunk_volume (int or float, optional): Target approximate number of
                sites per output chunk. This is stored and later used to pick
                chunking in `get_chunk_positions`/`generate_sample_single`. Defaults to
                12_500_000.
            sample_type (str, optional): "single" (default) or "poly". Controls
                whether subsequent generation is single crystal or polycrystal.
            streaming (bool, optional): If True, enables streaming mode where
                chunks are generated on-demand during simulation rather than
                persisted to disk. This allows samples larger than disk capacity.
                Defaults to False.
            sample_shape (str, optional): "box" (default) or "ellipsoid".
                For "ellipsoid", atoms outside the axis-aligned ellipsoid
                inscribed in the bounding box are discarded. The semi-axes
                are dimensions/2 along x, y, z. Equal dimensions yield a
                sphere.

        Returns:
            None
        """
        # Clear any existing GPU cache from previous streaming session
        if hasattr(self, '_streaming_gpu_seeds_cp') and self._streaming_gpu_seeds_cp is not None:
            self._clear_streaming_gpu_cache()

        # Cache numeric forms in single precision for consistency
        self._dimensions = np.array(dimensions, dtype=np.float32)
        self._offset = np.array(offset, dtype=np.float32)

        # Start from no rotation; store chunk_volume as a scalar
        self._rotation = np.eye(3, dtype=np.float32)
        if isinstance(chunk_volume, str):
            if chunk_volume.strip().lower() != "auto":
                raise ValueError("chunk_volume must be a number of atoms or 'auto'")
            chunk_volume = hardware.auto_chunk_volume()
            self._log("normal", f"[sample] chunk_volume='auto' -> {int(chunk_volume):,} atoms per chunk")
        self._chunk_volume = np.array(chunk_volume, dtype=np.float32)

        # Build diagonal matrix and precompute corners in sample frame
        self._matrix = np.diag(self.dimensions)

        # Corners are unit-cube corners scaled by dimensions and shifted by offset
        # Slightly rewritten for small overhead reduction (no functional change)
        self._corners = (self.get_unit_corners() @ self.matrix) - (self.dimensions * 0.5) + self.offset

        # Sample type, shape, and poly state
        self._sample_type = sample_type
        self._sample_shape = sample_shape

        # Streaming mode configuration
        self._streaming_mode = bool(streaming)
        self._streaming_cache = None
        if streaming:
            self._streaming_material = None  # Will be set during generate_*
            
    def read_sample_metadata(self):
        """
        Load JSON metadata from disk and restore core state.

        Reads `sample_metadata.json` from `self.directory` (or from a provided
        override path in the writer) and restores `_dimensions`, `_offset`,
        `_rotation`, `_chunk_total`, and `_sample_type` if present.

        Raises:
            FileNotFoundError: If the JSON metadata file does not exist.

        Returns:
            None
        """
        # Compose metadata path and validate its existence
        metadata_filename = os.path.join(self.directory, "sample_metadata.json")
        if not os.path.isfile(metadata_filename):
            raise FileNotFoundError(f"No JSON metadata file found at {metadata_filename}")

        # Parse JSON and restore internal arrays as NumPy types
        with open(metadata_filename, "r") as f:
            sample_metadata = json.load(f)

        # Convert lists back to NumPy arrays where applicable
        if sample_metadata["dimensions"] is not None:
            self._dimensions = np.array(sample_metadata["dimensions"], dtype=np.float32)
        if sample_metadata["offset"] is not None:
            self._offset = np.array(sample_metadata["offset"], dtype=np.float32)
        if sample_metadata["rotation"] is not None:
            self._rotation = np.array(sample_metadata["rotation"], dtype=np.float32)
        if sample_metadata["chunk_total"] is not None:
            self._chunk_total = int(sample_metadata["chunk_total"])
        if sample_metadata["sample_type"] is not None:
            self._sample_type = sample_metadata["sample_type"]
        if sample_metadata.get("alloy_species") is not None:
            self._alloy_species = sample_metadata["alloy_species"]
        if sample_metadata.get("alloy_concentrations") is not None:
            self._alloy_concentrations = sample_metadata["alloy_concentrations"]
        if sample_metadata.get("sample_shape") is not None:
            self._sample_shape = sample_metadata["sample_shape"]
        self._modifications = list(sample_metadata.get("modifications", []))
        self._species_labels = [str(x) for x in sample_metadata.get("species_labels", [])]

    ## Modification record
    # -------------------------------------
    @staticmethod
    def _modification_key(kind, params):
        """Canonical JSON string for a (kind, params) pair, used for equality."""
        def conv(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, dict):
                return {str(k): conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v
        return json.dumps({"kind": str(kind), "params": conv(params)}, sort_keys=True)

    def has_modification(self, kind, params):
        """
        True if an operation with this kind and parameters was already applied
        to the stored chunk files (see `record_modification`).
        """
        key = self._modification_key(kind, params)
        return any(self._modification_key(m.get("kind"), m.get("params")) == key
                   for m in getattr(self, "_modifications", []))

    def record_modification(self, kind, params):
        """
        Append an applied operation to the sample metadata and write it to disk.

        Args:
            kind (str): Operation name, e.g. "stacking_fault", "fe_nodal_field".
            params (dict): JSON-serialisable parameters that identify the
                operation. Two calls with equal kind and params are treated as
                the same operation by `has_modification`.
        """
        entry = json.loads(self._modification_key(kind, params))
        if not hasattr(self, "_modifications") or self._modifications is None:
            self._modifications = []
        self._modifications.append(entry)
        self.write_sample_metadata()

    ## Alloy helpers
    # -------------------------------------
    def _setup_alloy(self, alloy_species, alloy_concentrations, alloy_seed):
        """
        Validate and store alloy parameters for the current generation run.

        Args:
            alloy_species (list[str] | None): Element symbols for random
                assignment. None disables alloy mode.
            alloy_concentrations (list[float] | None): Per-species probabilities.
                Must sum to 1. None uses equal probabilities.
            alloy_seed (int | None): RNG seed for reproducibility.
        """
        if alloy_species is not None:
            alloy_species = list(alloy_species)
            if alloy_concentrations is None:
                n = len(alloy_species)
                alloy_concentrations = [1.0 / n] * n
            else:
                alloy_concentrations = list(alloy_concentrations)
                if len(alloy_concentrations) != len(alloy_species):
                    raise ValueError(
                        f"alloy_concentrations length ({len(alloy_concentrations)}) "
                        f"must match alloy_species length ({len(alloy_species)})"
                    )
                if abs(sum(alloy_concentrations) - 1.0) > 1e-6:
                    raise ValueError(
                        f"alloy_concentrations must sum to 1.0, got {sum(alloy_concentrations):.6f}"
                    )
            self._alloy_species = alloy_species
            self._alloy_concentrations = alloy_concentrations
            # A None seed still gets a fixed root, so streaming chunks are
            # reproducible within one session
            if alloy_seed is None:
                self._alloy_seed = int(np.random.SeedSequence().entropy)
            else:
                self._alloy_seed = int(alloy_seed)
            self._alloy_rng = np.random.default_rng(self._alloy_seed)
            self._alloy_lock = threading.Lock()
        else:
            self._alloy_species = None
            self._alloy_concentrations = None
            self._alloy_seed = None
            self._alloy_rng = None
            self._alloy_lock = None

    def _teardown_alloy(self):
        """Clear alloy state after generation is complete."""
        self._alloy_rng = None
        self._alloy_lock = None

    def _alloy_chunk_rng(self, geom_idx):
        """
        Generator for the alloy species of one geometric unit in streaming mode.

        Seeded from the root alloy seed and the unit index, so the same chunk
        gets the same species every time it is generated.

        Args:
            geom_idx (int): 0-based geometric chunk or region index.

        Returns:
            np.random.Generator | None: None when alloy mode is off.
        """
        if self._alloy_species is None or self._alloy_seed is None:
            return None
        return np.random.default_rng([int(self._alloy_seed), int(geom_idx)])

    def _build_species(self, base_species, n_tiles, mask=None, rng=None):
        """
        Build a species array, optionally randomizing for alloy mode.

        Tiles ``base_species`` by ``n_tiles``, applies ``mask`` if given,
        then (if alloy mode is active) replaces every element with a random
        draw from ``_alloy_species`` weighted by ``_alloy_concentrations``.

        Args:
            base_species (array-like): Per-unit-cell species labels.
            n_tiles (int): Number of unit-cell repeats.
            mask (np.ndarray | None): Boolean mask to select valid atoms.
            rng (np.random.Generator | None): Generator for the alloy draw. If
                None, the shared generator from `_setup_alloy` is used.

        Returns:
            np.ndarray: 1-D array of species strings.
        """
        spc = np.tile(base_species, n_tiles)
        if mask is not None:
            spc = spc[mask]
        if self._alloy_species is None:
            return spc
        if rng is not None:
            return np.array(rng.choice(self._alloy_species, size=len(spc), p=self._alloy_concentrations))
        if self._alloy_rng is not None:
            with self._alloy_lock:
                spc = np.array(
                    self._alloy_rng.choice(
                        self._alloy_species,
                        size=len(spc),
                        p=self._alloy_concentrations,
                    )
                )
        return spc

    ## Data Handling Functions
    # -------------------------------------
    # Generate sample
    def write_chunk_positions(self, data, chunk_num, override_directory=None):
        """
        Write a positions array for a specific chunk to disk.

        Saves a (N, 3) positions array as `atomic_positions_<chunk_num>.npy`
        either under `self.directory` or `override_directory` if provided.

        Args:
            data (np.ndarray): Array of shape (N, 3) with atomic positions.
            chunk_num (int): 1-based chunk index used in the output filename.
            override_directory (str, optional): Alternate directory root for
                output. If None, uses `self.directory`.

        Returns:
            None
        """
        # Compose the chunked filename based on the default basename
        base, ext = os.path.splitext(self._default_filenames[0])
        chunk_filename = f"{base}_{chunk_num}{ext}"

        # Persist the array in the appropriate directory
        target = os.path.join(override_directory if override_directory is not None
                              else self.directory, chunk_filename)
        np.save(target, data)
        if _chunk_cache() is not None:
            _chunk_cache().invalidate(key=target)
    
    def _encode_species(self, data):
        """
        Map a label array to integer codes, extending the label table as needed.

        Args:
            data (array-like): 1-D labels (strings) or codes (integers already
                indexing the label table).

        Returns:
            tuple: (codes uint8 or uint16, new_labels (bool)).
        """
        data = np.asarray(data)
        with self._species_lock:
            if data.dtype.kind in "iu":
                if data.size and int(data.max()) >= len(self._species_labels):
                    raise ValueError("species codes exceed the sample's label table")
                new = False
                codes = data
            else:
                labels, inv = np.unique(data.astype(str), return_inverse=True)
                lut = np.empty(labels.size, dtype=np.int64)
                new = False
                for i, lab in enumerate(labels):
                    lab = str(lab)
                    if lab not in self._species_labels:
                        self._species_labels.append(lab)
                        new = True
                    lut[i] = self._species_labels.index(lab)
                codes = lut[inv.reshape(-1)]
            dtype = np.uint8 if len(self._species_labels) <= 256 else np.uint16
            return codes.astype(dtype, copy=False), new

    def write_chunk_species(self, data, chunk_num, override_directory=None):
        """
        Write a species array for a specific chunk to disk.

        In the sample's own directory the labels are stored as integer codes
        (`atomic_species_<chunk_num>.npy`, one byte per atom) with the label
        table in the sample metadata, which is rewritten whenever a new label
        appears. In another directory, which has no label table, the labels
        themselves are stored; `load_chunk_species` reads both forms.

        Args:
            data (array-like): 1-D array of species labels or codes with length N.
            chunk_num (int): 1-based chunk index used in the output filename.
            override_directory (str, optional): Alternate directory root for
                output. If None, uses `self.directory`.

        Returns:
            None
        """
        base, ext = os.path.splitext(self._default_filenames[1])
        chunk_filename = f"{base}_{chunk_num}{ext}"
        same_dir = (override_directory is None
                    or os.path.abspath(override_directory) == os.path.abspath(self.directory))
        if not same_dir:
            target = os.path.join(override_directory, chunk_filename)
            np.save(target, np.asarray(data))
            if _chunk_cache() is not None:
                _chunk_cache().invalidate(key=target)
            return
        codes, new_labels = self._encode_species(data)
        target = os.path.join(self.directory, chunk_filename)
        np.save(target, codes)
        if _chunk_cache() is not None:
            _chunk_cache().invalidate(key=target)
        if new_labels:
            self.write_sample_metadata()
            
    def write_sample_metadata(self, override_directory=None):
        """
        Serialize critical fields to a JSON metadata file on disk.

        Writes `sample_metadata.json` containing `dimensions`, `offset`,
        `rotation`, `chunk_total`, and `sample_type`.

        Args:
            override_directory (str, optional): If provided, write the JSON to
                this directory instead of `self.directory`.

        Returns:
            None
        """
        # Convert NumPy arrays to Python lists so JSON can handle them
        sample_metadata = {
            "dimensions": self._dimensions.tolist() if self._dimensions is not None else None,
            "offset": self._offset.tolist() if self._offset is not None else None,
            "rotation": self._rotation.tolist() if self._rotation is not None else None,
            "chunk_total": int(self._chunk_total) if self._chunk_total is not None else None,
            "sample_type": self._sample_type if self._sample_type is not None else None,
            "alloy_species": self._alloy_species if self._alloy_species is not None else None,
            "alloy_concentrations": self._alloy_concentrations if self._alloy_concentrations is not None else None,
            "sample_shape": getattr(self, '_sample_shape', 'box'),
            "modifications": list(getattr(self, "_modifications", [])),
            "species_labels": list(getattr(self, "_species_labels", [])),
        }

        # Choose the output directory and filename
        if override_directory is not None:
            metadata_filename = os.path.join(override_directory, "sample_metadata.json")
        else:
            metadata_filename = os.path.join(self.directory, "sample_metadata.json")

        # Write a nicely formatted JSON file for human inspection and versioning
        with open(metadata_filename, "w") as f:
            json.dump(sample_metadata, f, indent=4)
        self._log("verbose", f"Metadata written to {metadata_filename} in JSON format.")
    
    def geometric_chunk_atoms(self, material=None):
        """
        Atoms in one generation chunk.

        `chunk_volume` is a volume: the generators stream geometric chunks of
        `chunk_volume / cell volume` unit cells (about 625k atoms for silicon
        at the default). File chunks are larger; see `max_chunk_atoms`.

        Args:
            material (crystal, optional): Provides `lattice_volume` and the
                basis atoms. If None, `chunk_volume` is returned as atoms.

        Returns:
            int: Atoms per geometric chunk, at least 1000.
        """
        try:
            cells = float(np.asarray(self.chunk_volume).ravel()[0]) / float(material.lattice_volume)
            basis = int(np.asarray(material.lattice_atom_cartesian).shape[0])
            return int(max(1000, cells * basis))
        except Exception:
            return int(np.asarray(self.chunk_volume).ravel()[0]) if self._chunk_volume is not None else 12_500_000

    def max_chunk_atoms(self):
        """
        Atoms in the largest file chunk.

        This is what a path that loads a chunk whole must hold. In streaming
        mode, or before any chunk exists, `chunk_volume` is returned as atoms.

        Returns:
            int: Atoms in the largest chunk.
        """
        total = int(self._chunk_total or 0)
        if total <= 0 or getattr(self, "_streaming_mode", False):
            return int(np.asarray(self.chunk_volume).ravel()[0]) if self._chunk_volume is not None else 12_500_000
        return max(int(self.chunk_atom_count(c)) for c in range(1, total + 1))

    def chunk_atom_count(self, chunk_number):
        """
        Atoms in a chunk, read from the file header without loading it.

        Args:
            chunk_number (int): 1-based chunk index.

        Returns:
            int: Atoms in the chunk. Streaming mode takes it from the chunk's
            generation or from the chunk mapping (a chunk not yet generated
            under the no-count mapping is generated); a file whose header
            cannot be read is loaded. With `set_custom_site_edit` the count
            is known only once the chunk is generated, so it is generated.
        """
        if not getattr(self, "_streaming_mode", False):
            base, ext = os.path.splitext(self._default_filenames[0])
            path = os.path.join(self.directory, f"{base}_{chunk_number}{ext}")
            try:
                return int(np.load(path, mmap_mode="r").shape[0])
            except Exception:
                pass
        known = getattr(self, "_streaming_counts", {}).get(int(chunk_number))
        if known is not None:
            return int(known)
        counts = getattr(self, "_streaming_geom_atom_counts", None)
        ranges = getattr(self, "_streaming_file_chunk_ranges", None)
        if (counts is not None and ranges is not None and 1 <= int(chunk_number) <= len(ranges)
                and getattr(self, "_custom_site_edit", None) is None):
            g0, g1, o0, o1 = ranges[int(chunk_number) - 1]
            return int(counts[g0:g1 + 1].sum() - o0 - (counts[g1] - o1))
        return int(np.asarray(self.load_chunk_positions(chunk_number, use_gpu=False, raw=True)).shape[0])

    def load_chunk_positions(self, chunk_number, use_gpu=True, raw=False):
        """
        Load a chunk's positions from disk, optionally on GPU.

        If `use_gpu` is True and CuPy is available, returns a `cp.ndarray`.
        Otherwise, returns an `np.ndarray`. If `self.enable_temp` is True,
        temperature-based displacements are applied via `apply_temperature`.

        In streaming mode, positions are generated on-demand instead of being
        loaded from disk.

        Args:
            chunk_number (int): 1-based chunk index to load.
            use_gpu (bool, optional): If True and CuPy is available, load using
                `cp.load` and return a GPU array. Defaults to True.
            raw (bool, optional): If True, return the stored positions without
                thermal expansion or thermal displacements even when
                `enable_temp` is set. Code that rewrites chunk files (defects,
                deformation) must use this so a thermal realisation is never
                baked into the stored sample.

        Returns:
            np.ndarray or cp.ndarray: Array of shape (N, 3) containing positions.

        Raises:
            FileNotFoundError: If the chunk file does not exist (raised by the
                underlying loader).
            ValueError: If temperature application is enabled and an unknown
                distribution was configured.
            RuntimeError: In streaming mode, if material reference is not set.
        """
        # STREAMING MODE: generate on-demand instead of loading from disk
        if getattr(self, "_streaming_mode", False):
            return self._generate_chunk_on_demand(chunk_number, use_gpu, return_positions=True)

        # Compose the on-disk filename for this chunk
        base, ext = os.path.splitext(self._default_filenames[0])
        positions_filename = f"{base}_{chunk_number}{ext}"
        full_path = os.path.join(self.directory, positions_filename)

        # Load through the host chunk cache (a hit skips the disk), then to
        # the device if requested.  Host callers get their own copy, so an
        # in-place edit never reaches the cached array.
        cache = _chunk_cache()
        cached = cache.get(full_path) if cache is not None else None
        if cached is None:
            cached = np.load(full_path)
            if cache is not None:
                cache.put(full_path, cached)
        if use_gpu and (cp is not None):
            positions = cp.asarray(cached)
        else:
            positions = np.array(cached, copy=True)

        # Thermal effects are applied on load only; raw=True skips them.
        if self.enable_temp is True and not raw:
            # Determine temperature from temp_params (index 1 is sigma/T_K)
            # For gaussian mode, use reference temperature for expansion calculation
            distribution = self.temp_params[0]
            if distribution.lower() in ('gaussian', 'normal'):
                T_K = getattr(self, '_thermal_expansion_T_ref', 300.0)
            else:
                T_K = float(self.temp_params[1])

            # Apply thermal expansion first (scales equilibrium positions)
            if getattr(self, '_thermal_expansion_enabled', False):
                positions = self.apply_thermal_expansion(positions, T_K)

            # Apply thermal vibrations (random displacements around scaled positions)
            # Note: 'sigma' now means 'temperature_K' when distribution='einstein' or 'debye'
            positions = self.apply_temperature(
                positions,
                distribution=distribution,
                sigma=self.temp_params[1],
                max_displacement=self.temp_params[2],
                seed=self.temp_params[3],
                chunk_number=chunk_number  # enables per-species masses if configured
            )
        return positions

    def load_chunk_species(self, chunk_number, use_gpu=True, codes=False):
        """
        Load a chunk's species, as labels or as codes with a label table.

        Chunk files hold integer codes (see `write_chunk_species`); files
        written by older versions hold the labels themselves and are read the
        same way. In streaming mode, species are generated on demand.

        Args:
            chunk_number (int): 1-based chunk index to load.
            use_gpu (bool, optional): With `codes=True` and CuPy available,
                return the codes on the device. Label arrays are always host
                arrays (CuPy has no string dtype).
            codes (bool, optional): If True return `(codes, labels)`, where
                `labels[codes]` are the per-atom labels; this avoids building
                the label array at all. Defaults to False.

        Returns:
            np.ndarray of labels, shape (N,), or the tuple `(codes, labels)`.

        Raises:
            FileNotFoundError: If the chunk file does not exist.
            ValueError: If a code exceeds the label table (metadata missing).
            RuntimeError: In streaming mode, if material reference is not set.
        """
        if getattr(self, "_streaming_mode", False):
            arr = self._generate_chunk_on_demand(chunk_number, False, return_positions=False)
        else:
            base, ext = os.path.splitext(self._default_filenames[1])
            spath = os.path.join(self.directory, f"{base}_{chunk_number}{ext}")
            cache = _chunk_cache()
            arr = cache.get(spath) if cache is not None else None
            if arr is None:
                arr = np.load(spath)
                if cache is not None:
                    cache.put(spath, arr)
        arr = np.asarray(arr)

        if arr.dtype.kind in "iu":
            labels = np.asarray(getattr(self, "_species_labels", []), dtype=str)
            if arr.size and int(arr.max()) >= labels.size:
                raise ValueError(
                    f"species codes in chunk {chunk_number} exceed the label table "
                    f"({labels.size} labels); read_sample_metadata() may be missing")
            if codes:
                return (cp.asarray(arr) if (use_gpu and cp is not None) else arr), labels
            return labels[arr]

        # Labels stored directly
        if codes:
            labels, inv = np.unique(arr.astype(str), return_inverse=True)
            inv = inv.reshape(-1).astype(np.uint8 if labels.size <= 256 else np.uint16)
            return (cp.asarray(inv) if (use_gpu and cp is not None) else inv), labels
        return np.array(arr, copy=True)

    # -------------------------------------
    # Streaming mode helpers
    # -------------------------------------
    @staticmethod
    def _in_box_mask(positions, dims, xp):
        """
        Half-open in-box test in the [0, dimensions) sample frame.

        Each axis accepts [-SAMPLE_BOX_TOL, L - SAMPLE_BOX_TOL), so a site that
        rounds onto the lower face is kept and one on the upper face is dropped
        regardless of which side of the face float32 puts it.

        Args:
            positions (np.ndarray | cp.ndarray): (N, 3) float32 positions.
            dims (array-like): Length-3 box lengths.
            xp: Array module of `positions` (np or cp).

        Returns:
            (N,) boolean array on the same backend.
        """
        tol = np.float32(SAMPLE_BOX_TOL)
        hi = xp.asarray(dims, dtype=xp.float32) - tol
        return xp.all((positions >= -tol) & (positions < hi), axis=1)

    def _shape_mask(self, positions, xp):
        """
        Box test plus, for ellipsoid samples, the inscribed-ellipsoid test.

        Args:
            positions (np.ndarray | cp.ndarray): (N, 3) float32 positions in
                the [0, dimensions) frame.
            xp: Array module of `positions` (np or cp).

        Returns:
            (N,) boolean array on the same backend.
        """
        dims = xp.asarray(self.dimensions, dtype=xp.float32)
        mask = self._in_box_mask(positions, dims, xp)
        if getattr(self, '_sample_shape', 'box') == 'ellipsoid':
            semi = dims * 0.5
            norm_sq = ((positions[:, 0] - semi[0]) / semi[0]) ** 2 + \
                      ((positions[:, 1] - semi[1]) / semi[1]) ** 2 + \
                      ((positions[:, 2] - semi[2]) / semi[2]) ** 2
            mask = mask & (norm_sq <= 1.0)
        fn = getattr(self, '_custom_shape_fn', None)
        if fn is not None:
            mask = mask & xp.asarray(fn(positions, xp), dtype=bool)
        return mask

    def site_mask(self, positions, xp=None):
        """
        True where points of the sample frame lie inside the sample's shape.

        The test the generator applies to lattice sites (box, ellipsoid and
        any custom shape), for points in the frame of the generated atoms
        (box centred on ``offset``).

        Args:
            positions: (N, 3) points in the sample frame.
            xp: Array module (np or cp); default from `positions`.

        Returns:
            (N,) boolean array on the same backend.
        """
        if xp is None:
            xp = cp if (cp is not None and isinstance(positions, cp.ndarray)) else np
        P = xp.asarray(positions, dtype=xp.float32).reshape(-1, 3)
        shift = xp.asarray(np.asarray(self.dimensions, dtype=np.float64) * 0.5
                           - np.asarray(self.offset, dtype=np.float64), dtype=xp.float32)
        return self._shape_mask(P + shift, xp)

    def set_custom_displacement(self, disp_fn):
        """
        Displacement field applied to every generated site (single-crystal
        generation), after the box/shape cut and the centering offset.

        Args:
            disp_fn: callable ``(positions, xp) -> (N, 3) displacement`` in
                Angstrom.  ``positions`` is (N, 3) float32 in the sample
                frame (box centred on ``offset``, before any stage
                transform); ``xp`` is numpy or cupy, matching ``positions``.
                None removes the field.  Atoms are moved, never removed, so
                a displacement with a jump across a cut plane produces a
                stacking fault / Volterra dislocation (see
                `set_custom_site_edit` to remove or add atoms).
        """
        self._custom_disp_fn = disp_fn

    def set_custom_site_edit(self, edit_fn):
        """
        Edit applied to every streamed file chunk after its displacement.

        For changes a displacement cannot make, such as the removal and
        insertion of atoms that complete a Volterra cut (see
        `Defects.volterra_cut_repair`), followed by a relaxation. Streaming
        samples only; a sample on disk is edited chunk by chunk (for
        dislocations, `Defects.finalize_dislocation_sample`).

        Args:
            edit_fn: callable ``(sites, positions, species, xp) ->
                (positions, species)``. ``sites`` and ``positions`` are the
                chunk's undisplaced and displaced atoms, (N, 3) float32 in
                the frame of `set_custom_displacement` (on the device when
                ``xp`` is cupy); ``species`` is the (N,) host array of the
                chunk (labels or codes). The returned arrays may hold any
                number of atoms. None removes the edit.
        """
        self._custom_site_edit = edit_fn

    def _apply_custom_displacement(self, positions, xp):
        fn = getattr(self, '_custom_disp_fn', None)
        if fn is None or positions.shape[0] == 0:
            return positions
        u = xp.asarray(fn(positions, xp), dtype=xp.float32)
        return (positions + u).astype(xp.float32)

    def set_custom_species(self, mask_fn, species=None):
        """
        Species substitution applied during generation (disk and streaming).

        Sites where ``mask_fn`` returns True take the label ``species``, for
        example a precipitate of another element on the host lattice. It is
        applied on disk, in streaming chunks generated on the device and in
        those generated on the host, and a label longer than the host's
        (e.g. 'Si' on a 'C' lattice) is written in full.

        Args:
            mask_fn: callable ``(positions, xp) -> bool array (N,)``.
                ``positions`` is (N, 3) float32 in the sample frame (box
                centred on ``offset``) after any custom displacement, so a
                region defined on the undisplaced lattice must use the
                displaced boundary; ``xp`` is numpy or cupy, matching
                ``positions``. None removes the substitution.
            species (str): Element label given to the selected sites.
        """
        if mask_fn is None:
            self._custom_species = None
            return
        if species is None:
            raise ValueError("set_custom_species needs a species label")
        self._custom_species = (mask_fn, str(species))

    def _apply_custom_species(self, positions, species, xp=np):
        """Apply set_custom_species to one chunk; species labels or codes."""
        cs = getattr(self, '_custom_species', None)
        if cs is None or len(species) == 0:
            return species
        fn, label = cs
        m = fn(positions, xp)
        if cp is not None and isinstance(m, cp.ndarray):
            m = m.get()
        m = np.asarray(m, dtype=bool)
        if not m.any():
            return species
        species = np.array(species, copy=True)
        if species.dtype.kind in "iu":
            code, _ = self._encode_species(np.array([label]))
            if int(code[0]) > np.iinfo(species.dtype).max:
                species = species.astype(np.uint16)
            species[m] = code[0]
        else:
            if species.dtype.kind == "U" and species.dtype.itemsize // 4 < len(label):
                species = species.astype(f"<U{len(label)}")
            species[m] = label
        return species

    def set_custom_shape(self, mask_fn):
        """
        Extra site filter applied during single-crystal generation.

        Args:
            mask_fn: callable ``(positions, xp) -> bool array (N,)``.
                ``positions`` is (N, 3) float32 in the [0, dimensions) sample
                frame (box corner at the origin, before the centering
                offset); ``xp`` is numpy or cupy, matching ``positions``.
                None removes the filter.  Sites where it returns False are
                dropped; the box (and ellipsoid, if set) test still applies.
        """
        self._custom_shape_fn = mask_fn

    def _get_chunk_atom_count(self, material, chunk_position, chunk_dimensions, use_gpu=False):
        """
        Count atoms in a geometric chunk without storing positions.

        Applies the same box and shape masks as get_atomic_data, on the same
        backend, so the count matches what a later generation of the chunk
        produces.

        Args:
            material: Crystal material object.
            chunk_position: (3,) array of chunk origin.
            chunk_dimensions: (3,) array of chunk size in lattice units.
            use_gpu (bool, optional): Count on the GPU if CuPy is available.
                Defaults to False.

        Returns:
            int: Number of atoms in this geometric chunk.
        """
        use_gpu = bool(use_gpu and (cp is not None))
        xp = cp if use_gpu else np

        lattice_positions = self.get_lattice_positions(
            material, chunk_position, chunk_dimensions, use_gpu=use_gpu
        )
        if lattice_positions.shape[0] == 0:
            return 0

        basis = xp.asarray(material.lattice_atom_cartesian, dtype=xp.float32)
        atomic_positions_S = (
            lattice_positions[:, xp.newaxis, :].astype(xp.float32) + basis[xp.newaxis, :, :]
        ).reshape(-1, 3)

        return int(self._shape_mask(atomic_positions_S, xp).sum())

    def _compute_streaming_chunk_mapping(self, material, flush_size, exact=True):
        """
        Pre-compute mapping from file chunks to geometric chunks.

        This allows streaming mode to produce the same number of chunks
        as non-streaming mode (which accumulates atoms up to flush_size).

        Args:
            material: Crystal material object.
            flush_size (int): Number of atoms per file chunk.
            exact (bool, optional): Count the atoms of every geometric chunk
                first, so streamed chunks hold exactly flush_size atoms like
                written ones. False (single crystals) skips that pass over
                the sample: a streamed chunk is then a run of whole geometric
                chunks holding at most flush_size sites. Defaults to True.
        """
        poly = (self._sample_type == "poly")
        num_geom = self._grain_regions.shape[0] if poly else self._chunk_positions.shape[0]
        flush_size = int(flush_size)
        self._streaming_cache = None
        self._streaming_counts = {}
        self._streaming_flush_size = flush_size

        if not exact and not poly:
            sites = (int(np.prod(np.asarray(self._chunk_dimensions, dtype=np.int64)))
                     * int(np.asarray(material.lattice_atom_cartesian).shape[0]))
            per = max(1, flush_size // max(1, sites))
            self._streaming_geom_atom_counts = None
            self._streaming_file_chunk_ranges = [(g0, min(g0 + per, num_geom) - 1, 0, None)
                                                 for g0 in range(0, num_geom, per)]
            self._chunk_total = len(self._streaming_file_chunk_ranges)
            self._log("normal", f"[sample] Streaming mode: {num_geom} geometric chunks in runs of {per} "
                                f"-> {self._chunk_total} chunks (no count pass)")
            return

        # Count atoms in each geometric chunk on the backend that will serve them
        use_gpu = getattr(self, '_streaming_use_gpu', True)
        geom_counts = []
        for i in range(num_geom):
            if poly:
                count = self._get_region_atom_count(material, i, use_gpu=use_gpu)
            else:
                count = self._get_chunk_atom_count(
                    material, self._chunk_positions[i], self._chunk_dimensions, use_gpu=use_gpu
                )
            geom_counts.append(count)

        self._streaming_geom_atom_counts = np.array(geom_counts, dtype=np.int64)
        self._streaming_flush_size = flush_size

        # Build file chunk ranges
        # Each range is (start_geom_idx, end_geom_idx, start_offset, end_offset)
        # where offsets are within the respective geometric chunks
        ranges = []
        current_file_chunk_start_geom = 0
        current_file_chunk_start_offset = 0
        accumulated = 0

        for i, count in enumerate(geom_counts):
            accumulated += count

            while accumulated >= flush_size:
                # This file chunk ends somewhere in geometric chunk i
                overflow = accumulated - flush_size
                end_offset = count - overflow

                ranges.append((
                    current_file_chunk_start_geom,
                    i,
                    current_file_chunk_start_offset,
                    end_offset
                ))

                # Start next file chunk from where we left off in geometric chunk i
                current_file_chunk_start_geom = i
                current_file_chunk_start_offset = end_offset
                accumulated = overflow

        # Handle tail (remaining atoms that don't fill a full flush_size)
        if accumulated > 0:
            last_geom_idx = num_geom - 1
            ranges.append((
                current_file_chunk_start_geom,
                last_geom_idx,
                current_file_chunk_start_offset,
                geom_counts[last_geom_idx] if last_geom_idx >= 0 else 0
            ))

        self._streaming_file_chunk_ranges = ranges
        self._chunk_total = len(ranges)

        self._log("normal", f"[sample] Streaming mode: {num_geom} geometric chunks mapped to {len(ranges)} file chunks")

    def _generate_geometric_chunk(self, geom_idx, use_gpu=True, return_sites=False):
        """
        Generate atoms for a single geometric unit.

        Dispatches to single-crystal or polycrystal generation as appropriate.
        For a single crystal the unit is a geometric chunk; for a polycrystal it
        is a grain region, since each grain carries its own rotated lattice.
        Uses GPU acceleration when available for better performance.

        Args:
            geom_idx (int): 0-based chunk index, or region index for a polycrystal.
            use_gpu (bool): Whether to use GPU acceleration. Defaults to True.
            return_sites (bool): Also return the undisplaced sites (single
                crystals only).

        Returns:
            tuple: (positions, species) NumPy arrays for this unit, and the
            sites with ``return_sites``.
        """
        material = self._streaming_material

        if self._sample_type == "poly":
            if return_sites:
                raise NotImplementedError("set_custom_site_edit is for single crystals")
            return self._generate_poly_geometric_chunk(geom_idx, use_gpu=use_gpu)
        else:
            # get_atomic_data returns host arrays when return_on_gpu is False
            return self.get_atomic_data(material, self._chunk_positions[geom_idx],
                                        self._chunk_dimensions, use_gpu=use_gpu,
                                        species_rng=self._alloy_chunk_rng(geom_idx),
                                        return_sites=return_sites)

    def _generate_poly_geometric_chunk(self, geom_idx, use_gpu=True):
        """
        Generate polycrystal atoms for a single generation region.

        For polycrystals the geometric unit is a grain region rather than a
        shared chunk, because every grain carries its own rotated lattice.
        Uses GPU acceleration when available for better performance.

        Args:
            geom_idx (int): 0-based region index.
            use_gpu (bool): Whether to use GPU acceleration. Defaults to True.

        Returns:
            tuple: (positions, species) NumPy arrays for this region.
        """
        material = self._streaming_material

        # Determine if GPU path is available
        gpu_available = (use_gpu and cp is not None)
        gpu_count = 0
        if gpu_available:
            try:
                gpu_count = int(cp.cuda.runtime.getDeviceCount())
                gpu_available = (gpu_count > 0)
            except Exception as e:
                self._log("debug", f"[sample] GPU detection failed: {type(e).__name__}: {e}")
                gpu_available = False

        species_rng = self._alloy_chunk_rng(geom_idx)

        # Try GPU path first
        if gpu_available:
            try:
                return self._generate_grain_region(material, geom_idx, use_gpu=True,
                                                   species_rng=species_rng)
            except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as e:
                # GPU memory or runtime error -> fall through to CPU path
                self._log("normal", f"[sample] GPU streaming chunk generation failed (OOM/runtime), falling back to CPU: {e}")
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            except Exception as e:
                # Unexpected error - log it and re-raise to help debugging
                self._log("normal", f"[sample] GPU streaming chunk generation failed with unexpected error: {type(e).__name__}: {e}")
                raise

        # CPU fallback path
        return self._generate_grain_region(material, geom_idx, use_gpu=False,
                                           species_rng=species_rng)

    def _clear_streaming_gpu_cache(self):
        """
        Clear GPU cache for streaming mode invariants.

        Frees GPU memory used by cached seeds, rotations, and other invariants,
        and drops the cached file chunk. Safe to call even if the cache was
        never initialized.
        """
        self._streaming_cache = None
        self._streaming_gpu_seeds_cp = None
        self._streaming_gpu_rotations_cp = None
        self._streaming_gpu_lattice_cp = None
        self._streaming_gpu_offset_cp = None
        self._streaming_gpu_dim_half_cp = None

        if cp is not None:
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

    def _generate_chunk_on_demand(self, chunk_number, use_gpu=True, return_positions=True):
        """
        Generate a file chunk on-demand for streaming mode.

        Uses the pre-computed mapping from file chunks to geometric chunks to
        generate atoms that match what non-streaming mode would produce.

        Args:
            chunk_number (int): 1-based file chunk index.
            use_gpu (bool): Whether to use GPU and/or return GPU arrays.
            return_positions (bool): If True, return positions; if False, return species.

        Returns:
            Positions array (N, 3) or species array (N,) depending on return_positions.

        Raises:
            RuntimeError: If streaming mode is active but material reference is not set.
            ValueError: If chunk_number is out of range.
        """
        if self._streaming_material is None:
            raise RuntimeError("Streaming mode requires material; call generate_sample_single/poly first")

        if self._streaming_file_chunk_ranges is None:
            raise RuntimeError("Streaming chunk mapping not computed; call generate_sample_single/poly first")

        file_chunk_idx = chunk_number - 1
        if file_chunk_idx < 0 or file_chunk_idx >= len(self._streaming_file_chunk_ranges):
            raise ValueError(f"chunk_number {chunk_number} out of range [1, {len(self._streaming_file_chunk_ranges)}]")

        # The last generated file chunk is kept, so a positions load followed
        # by a species load (or a repeated load) does not regenerate it. The
        # lock also makes two threads asking for the same chunk generate once.
        # Positions generated on the device are handed over once, without a
        # copy: the caller owns them from then on; the species stay cached.
        with self._streaming_cache_lock:
            cached = self._streaming_cache
            if (cached is not None and cached[0] == chunk_number
                    and (cached[1] is not None or not return_positions)):
                positions, species = cached[1], cached[2]
            else:
                positions, species = self._generate_file_chunk(file_chunk_idx)
                self._streaming_cache = (chunk_number, positions, species)
                self._streaming_counts[int(chunk_number)] = int(positions.shape[0])
            on_device = (cp is not None) and isinstance(positions, cp.ndarray)
            if return_positions and on_device:
                self._streaming_cache = (chunk_number, None, species)

        if not return_positions:
            result = species
        elif self.enable_temp and positions.shape[0] > 0:
            # Thermal effects produce a fresh array; the cached one stays raw
            distribution = self.temp_params[0]
            if distribution.lower() in ('gaussian', 'normal'):
                T_K = getattr(self, '_thermal_expansion_T_ref', 300.0)
            else:
                T_K = float(self.temp_params[1])

            if getattr(self, '_thermal_expansion_enabled', False):
                positions = self.apply_thermal_expansion(positions, T_K)

            result = self.apply_temperature(
                positions,
                distribution=distribution,
                sigma=self.temp_params[1],
                max_displacement=self.temp_params[2],
                seed=self.temp_params[3],
                chunk_number=chunk_number
            )
        elif on_device:
            result = positions
        else:
            # Hand out a copy so a caller writing in place cannot alter the cache
            result = positions.copy()

        # The backend the caller asked for
        if use_gpu and (cp is not None):
            return cp.asarray(result)
        if (cp is not None) and isinstance(result, cp.ndarray):
            return result.get()
        return result

    def _generate_file_chunk(self, file_chunk_idx):
        """
        Generate the atoms of one streaming file chunk from its geometric units.

        Args:
            file_chunk_idx (int): 0-based index into `_streaming_file_chunk_ranges`.

        Returns:
            tuple: (positions, species) NumPy arrays, positions float32 (N, 3).
        """
        start_geom, end_geom, start_offset, end_offset = self._streaming_file_chunk_ranges[file_chunk_idx]

        # In streaming mode, use the GPU setting from sample generation, not from caller
        effective_use_gpu = getattr(self, '_streaming_use_gpu', True)
        edit = getattr(self, '_custom_site_edit', None)
        if effective_use_gpu and (cp is not None) and self._sample_type != "poly":
            return self._generate_file_chunk_device(start_geom, end_geom, start_offset, end_offset)

        all_pos = []
        all_spc = []
        all_sites = []
        for geom_idx in range(start_geom, end_geom + 1):
            out = self._generate_geometric_chunk(geom_idx, use_gpu=effective_use_gpu,
                                                 return_sites=edit is not None)
            pos, spc = out[0], out[1]
            sites = out[2] if edit is not None else None

            if pos.shape[0] == 0:
                continue
            # set_custom_species, on the whole geometric chunk as the device
            # path does
            spc = self._apply_custom_species(
                pos, spc, cp if (cp is not None and isinstance(pos, cp.ndarray)) else np)

            # Boundary geometric chunks are shared with the neighbouring file chunk
            lo, hi = 0, pos.shape[0]
            if geom_idx == start_geom:
                lo = start_offset
            if geom_idx == end_geom and end_offset is not None:
                hi = end_offset
            pos = pos[lo:hi]
            spc = spc[lo:hi]
            if sites is not None:
                sites = sites[lo:hi]

            if pos.shape[0] > 0:
                all_pos.append(pos)
                all_spc.append(spc)
                if sites is not None:
                    all_sites.append(sites)

        if all_pos:
            positions, species = np.concatenate(all_pos, axis=0), np.concatenate(all_spc, axis=0)
            if edit is not None:
                positions, species = edit(np.concatenate(all_sites, axis=0), positions, species, np)
                positions = np.ascontiguousarray(np.asarray(positions, dtype=np.float32))
                species = np.asarray(species)
            return positions, species
        return np.zeros((0, 3), dtype=np.float32), np.array([], dtype=object)

    def _generate_file_chunk_device(self, start_geom, end_geom, start_offset, end_offset):
        """
        Generate one streaming file chunk of a single crystal on the device.

        Positions stay on the GPU (float32, (N, 3)); species are host codes
        into `_species_labels`, built without a per-atom label array: an
        ordered basis tiles its codes on the device, an alloy draws from the
        per-chunk generator of the file path (same species as a written
        sample). Runs on the current stream and is complete on return.

        Args:
            start_geom, end_geom (int): Geometric chunks of this file chunk.
            start_offset, end_offset (int): Atom offsets within the first and
                last geometric chunk.

        Returns:
            tuple: (positions_cp, codes_np)
        """
        material = self._streaming_material
        stream = cp.cuda.get_current_stream()
        cell_codes, _ = self._encode_species(np.asarray(material.species).astype(str))
        alloy = self._alloy_species is not None
        alloy_codes = None
        if alloy:
            alloy_codes, _ = self._encode_species(np.asarray(self._alloy_species).astype(str))
        uniform = (not alloy) and bool(np.all(cell_codes == cell_codes[0]))
        cell_codes_cp = None if (uniform or alloy) else cp.asarray(cell_codes)
        lattice_cp = cp.asarray(material.lattice_atom_cartesian, dtype=cp.float32)
        offset_cp = cp.asarray(self.offset, dtype=cp.float32)
        dim_half_cp = cp.asarray(self.dimensions * 0.5, dtype=cp.float32)

        edit = getattr(self, '_custom_site_edit', None)
        all_pos = []
        all_spc = []
        all_sites = []
        for geom_idx in range(start_geom, end_geom + 1):
            out = self.get_atomic_data(
                material, self._chunk_positions[geom_idx], self._chunk_dimensions,
                use_gpu=True, stream=stream, return_on_gpu=True,
                lattice_atom_cartesian_cp=lattice_cp, offset_gpu=offset_cp,
                dim_half_gpu=dim_half_cp, return_sites=edit is not None)
            pos, mask, n_sites = out[0], out[1], out[2]
            sites = out[3] if edit is not None else None
            n = int(pos.shape[0])
            if n == 0:
                continue
            if alloy:
                rng = self._alloy_chunk_rng(geom_idx)
                spc = alloy_codes[rng.choice(len(self._alloy_species), size=n,
                                             p=self._alloy_concentrations)]
            elif uniform:
                spc = np.full(n, cell_codes[0], dtype=cell_codes.dtype)
            else:
                spc = cp.tile(cell_codes_cp, int(n_sites))[mask].get()
            del mask
            spc = self._apply_custom_species(pos, spc, cp)

            # Boundary geometric chunks are shared with the neighbouring file chunk
            lo = start_offset if geom_idx == start_geom else 0
            hi = end_offset if (geom_idx == end_geom and end_offset is not None) else n
            if lo > 0 or hi < n:
                pos = pos[lo:hi]
                spc = spc[lo:hi]
                if sites is not None:
                    sites = sites[lo:hi]
            if pos.shape[0] > 0:
                all_pos.append(pos)
                all_spc.append(spc)
                if sites is not None:
                    all_sites.append(sites)

        if all_pos:
            positions = all_pos[0] if len(all_pos) == 1 else cp.concatenate(all_pos, axis=0)
            species = np.concatenate(all_spc, axis=0)
            if edit is not None:
                sites = all_sites[0] if len(all_sites) == 1 else cp.concatenate(all_sites, axis=0)
                positions, species = edit(sites, positions, species, cp)
                del sites
                positions = cp.asarray(positions, dtype=cp.float32)
                species = np.asarray(species)
        else:
            positions = cp.zeros((0, 3), dtype=cp.float32)
            species = np.zeros((0,), dtype=cell_codes.dtype)
        stream.synchronize()
        return cp.ascontiguousarray(positions), species

    # -------------------------------------

    # -------------------------------------
    # KNN search
    def write_chunk_nn_indices(self, index_list, chunk_num, override_directory=None):
        """
        Write neighbor index lists for a chunk to a compact NPZ.

        Produces ``nearest_neighbors_indices_<chunk_num>.npz`` containing:
        - ``flat_idx``: concatenated neighbor indices for all atoms.
        - ``offsets``: start positions for each atom's neighbor list
          (length n_atoms + 1; offsets[i+1] - offsets[i] = neighbors of atom i).

        Args:
            index_list (list[np.ndarray]): Ragged list where ``index_list[i]`` is
                a 1-D integer array of neighbor indices for atom ``i``.
            chunk_num (int): 1-based chunk number used in the output filename.
            override_directory (str | None): If provided, write to this directory
                instead of ``self.directory``.

        Returns:
            None
        """
        # Compose output path
        base_name = "nearest_neighbors_indices"
        filename = f"{base_name}_{chunk_num}.npz"
        if override_directory is not None:
            save_path = os.path.join(override_directory, filename)
        else:
            save_path = os.path.join(self.directory, filename)

        # Number of atoms equals number of sub-arrays
        n_atoms = len(index_list)

        # Build lengths and offsets to delimit each atom's sub-array
        lengths = [arr.size for arr in index_list]
        offsets = np.zeros(n_atoms + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)

        # Flatten the ragged structure into a single array
        if n_atoms > 0:
            flat_idx = np.concatenate(index_list)
        else:
            # Empty case: produce valid, empty arrays
            flat_idx = np.zeros(0, dtype=np.int32)

        # Save compressed representation
        np.savez(save_path, flat_idx=flat_idx, offsets=offsets)
        

    def write_chunk_nn_phase(self, phase_list, chunk_num, override_directory=None):
        """
        Write neighbor phases for a chunk to a compact NPZ.

        Produces ``nearest_neighbors_phase_<chunk_num>.npz`` containing:
        - ``flat_phase``: concatenated float phases for all atoms' neighbors.
        - ``offsets``: start positions for each atom's neighbor list.

        Args:
            phase_list (list[np.ndarray]): Ragged list where ``phase_list[i]`` is
                a 1-D float array (float32 recommended) of phases for atom ``i``.
            chunk_num (int): 1-based chunk number used in the output filename.
            override_directory (str | None): If provided, write to this directory
                instead of ``self.directory``.

        Returns:
            None
        """
        # Compose output path
        base_name = "nearest_neighbors_phase"
        filename = f"{base_name}_{chunk_num}.npz"
        if override_directory is not None:
            save_path = os.path.join(override_directory, filename)
        else:
            save_path = os.path.join(self.directory, filename)

        n_atoms = len(phase_list)

        # Offsets delimit each atom's sub-array inside the flattened vector
        lengths = [arr.size for arr in phase_list]
        offsets = np.zeros(n_atoms + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)

        # Flatten ragged list
        if n_atoms > 0:
            flat_phase = np.concatenate(phase_list)
        else:
            flat_phase = np.zeros(0, dtype=np.float32)

        # Persist to disk
        np.savez(save_path, flat_phase=flat_phase, offsets=offsets)

    def write_chunk_nn_scatter(self, scatter_list, chunk_num, override_directory=None):
        """
        Write neighbor wavevectors for a chunk to a compact NPZ.

        Each element of ``scatter_list`` has shape ``(N_i, 3)`` with columns
        ``[kx, ky, kz]``. This function writes:
        - ``flat_kx``, ``flat_ky``, ``flat_kz``: concatenated components.
        - ``offsets``: start indices per atom so the ragged lists can be rebuilt.

        Args:
            scatter_list (list[np.ndarray]): Ragged list where ``scatter_list[i]``
                has shape ``(N_i, 3)`` containing neighbor wavevectors for atom ``i``.
            chunk_num (int): 1-based chunk number used in the output filename.
            override_directory (str | None): If provided, write to this directory
                instead of ``self.directory``.

        Returns:
            None
        """
        # Compose output path
        base_name = "nearest_neighbors_scatter"
        filename = f"{base_name}_{chunk_num}.npz"
        if override_directory is not None:
            save_path = os.path.join(override_directory, filename)
        else:
            save_path = os.path.join(self.directory, filename)

        n_atoms = len(scatter_list)

        # Number of neighbors per atom and offsets into the flattened arrays
        lengths = [arr.shape[0] for arr in scatter_list]
        offsets = np.zeros(n_atoms + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)

        # Split and flatten kx, ky, kz components
        if n_atoms > 0:
            flat_kx = np.concatenate([arr[:, 0] for arr in scatter_list])
            flat_ky = np.concatenate([arr[:, 1] for arr in scatter_list])
            flat_kz = np.concatenate([arr[:, 2] for arr in scatter_list])
        else:
            flat_kx = np.zeros(0, dtype=np.float32)
            flat_ky = np.zeros(0, dtype=np.float32)
            flat_kz = np.zeros(0, dtype=np.float32)

        # Persist to disk
        np.savez(save_path, flat_kx=flat_kx, flat_ky=flat_ky, flat_kz=flat_kz, offsets=offsets)
        
    def write_chunk_nn_species(self, species_list, chunk_num, override_directory=None):
        """
        Write neighbor species for a chunk to a compact NPZ.

        Produces ``nearest_neighbors_species_<chunk_num>.npz`` with:
        - ``flat_species``: concatenated neighbor species values.
        - ``offsets``: start positions per atom (length n_atoms + 1).

        Note:
            ``flat_species`` dtype may be numeric or string depending on input.
            For maximum portability, prefer fixed-length dtypes over object arrays.

        Args:
            species_list (list[np.ndarray]): Ragged list where ``species_list[i]``
                is a 1-D array of species values for atom ``i``.
            chunk_num (int): 1-based chunk number used in the output filename.
            override_directory (str | None): If provided, write to this directory
                instead of ``self.directory``.

        Returns:
            None
        """
        # Compose output path
        base_name = "nearest_neighbors_species"
        filename = f"{base_name}_{chunk_num}.npz"
        if override_directory is not None:
            save_path = os.path.join(override_directory, filename)
        else:
            save_path = os.path.join(self.directory, filename)

        n_atoms = len(species_list)

        # Offsets delimit each atom's species slice inside the flattened vector
        lengths = [arr.size for arr in species_list]
        offsets = np.zeros(n_atoms + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)

        # Concatenate ragged species values
        if n_atoms > 0:
            flat_species = np.concatenate(species_list)
        else:
            # Empty case: choose a safe numeric dtype
            flat_species = np.array([], dtype=species_list[0].dtype if n_atoms > 0 else np.int32)

        # Persist to disk
        np.savez(save_path, flat_species=flat_species, offsets=offsets)

    def write_chunk_nn_dist(self, dist_list, chunk_num, override_directory=None):
        """
        Write neighbor distances for a chunk to a compact NPZ.

        Produces ``nearest_neighbors_dist_<chunk_num>.npz`` containing:
        - ``flat_dist``: concatenated float distances (Angstrom) for all atoms' neighbors.
        - ``offsets``: start positions for each atom's neighbor list.

        Args:
            dist_list (list[np.ndarray]): Ragged list where ``dist_list[i]`` is
                a 1-D float array (float32) of distances in Angstrom for atom ``i``.
            chunk_num (int): 1-based chunk number used in the output filename.
            override_directory (str | None): If provided, write to this directory
                instead of ``self.directory``.
        """
        base_name = "nearest_neighbors_dist"
        filename = f"{base_name}_{chunk_num}.npz"
        if override_directory is not None:
            save_path = os.path.join(override_directory, filename)
        else:
            save_path = os.path.join(self.directory, filename)

        n_atoms = len(dist_list)
        lengths = [arr.size for arr in dist_list]
        offsets = np.zeros(n_atoms + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)

        if n_atoms > 0:
            flat_dist = np.concatenate(dist_list)
        else:
            flat_dist = np.zeros(0, dtype=np.float32)

        np.savez(save_path, flat_dist=flat_dist, offsets=offsets)

    def load_chunk_nn_indices(self, chunk_num):
        """
        Load neighbor indices for a chunk.

        Reads ``nearest_neighbors_indices_<chunk_num>.npz`` and returns the
        flattened indices and offsets.

        Args:
            chunk_num (int): 1-based chunk number to load.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(flat_idx, offsets)`` where
            ``flat_idx`` is a 1-D int array of all neighbor indices and
            ``offsets`` is a 1-D int64 array of length n_atoms + 1.

        Raises:
            FileNotFoundError: If the NPZ file is missing.
        """
        # Build expected path and verify existence
        base_name = "nearest_neighbors_indices"
        filename = f"{base_name}_{chunk_num}.npz"
        full_path = os.path.join(self.directory, filename)
        if not os.path.isfile(full_path):
            raise FileNotFoundError(f"NN indices file not found: {full_path}")

        # Load arrays from NPZ
        with np.load(full_path) as data:
            flat_idx = data['flat_idx']
            offsets = data['offsets']

        return flat_idx, offsets


    def load_chunk_nn_phase(self, chunk_num):
        """
        Load neighbor phases for a chunk.

        Reads ``nearest_neighbors_phase_<chunk_num>.npz`` and returns the
        flattened phases and offsets.

        Args:
            chunk_num (int): 1-based chunk number to load.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(flat_phase, offsets)`` where
            ``flat_phase`` is a 1-D float array and ``offsets`` is a 1-D
            int64 array of length n_atoms + 1.

        Raises:
            FileNotFoundError: If the NPZ file is missing.
        """
        # Build expected path and verify existence
        base_name = "nearest_neighbors_phase"
        filename = f"{base_name}_{chunk_num}.npz"
        full_path = os.path.join(self.directory, filename)
        if not os.path.isfile(full_path):
            raise FileNotFoundError(f"NN phase file not found: {full_path}")

        # Load arrays from NPZ
        with np.load(full_path) as data:
            flat_phase = data['flat_phase']
            offsets = data['offsets']

        return flat_phase, offsets

    def load_chunk_nn_scatter(self, chunk_num):
        """
        Load neighbor wavevectors for a chunk.

        Reads ``nearest_neighbors_scatter_<chunk_num>.npz`` and returns the
        flattened ``kx``, ``ky``, ``kz`` arrays and the offsets vector.

        Args:
            chunk_num (int): 1-based chunk number to load.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                ``(flat_kx, flat_ky, flat_kz, offsets)``.

        Raises:
            FileNotFoundError: If the NPZ file is missing.
        """
        # Build expected path and verify existence
        base_name = "nearest_neighbors_scatter"
        filename = f"{base_name}_{chunk_num}.npz"
        full_path = os.path.join(self.directory, filename)
        if not os.path.isfile(full_path):
            raise FileNotFoundError(f"NN scatter file not found: {full_path}")

        # Load arrays from NPZ
        with np.load(full_path) as data:
            flat_kx = data['flat_kx']
            flat_ky = data['flat_ky']
            flat_kz = data['flat_kz']
            offsets = data['offsets']

        return flat_kx, flat_ky, flat_kz, offsets
    
    def load_chunk_nn_species(self, chunk_num):
        """
        Load neighbor species for a chunk.

        Reads ``nearest_neighbors_species_<chunk_num>.npz`` and returns the
        flattened species array and offsets.

        Example:
            To reconstruct the ragged lists::

                flat_spc, offsets = self.load_chunk_nn_species(chunk_num)
                species_list = [flat_spc[offsets[i]:offsets[i+1]]
                                for i in range(offsets.size - 1)]

        Args:
            chunk_num (int): 1-based chunk number to load.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(flat_species, offsets)``.

        Raises:
            FileNotFoundError: If the NPZ file is missing.
        """
        # Build expected path and verify existence
        base_name = "nearest_neighbors_species"
        filename = f"{base_name}_{chunk_num}.npz"
        full_path = os.path.join(self.directory, filename)
        if not os.path.isfile(full_path):
            raise FileNotFoundError(f"NN species file not found: {full_path}")

        # allow_pickle=True to support non-numeric species types if present
        with np.load(full_path, allow_pickle=True) as data:
            flat_species = data['flat_species']
            offsets = data['offsets']

        return flat_species, offsets

    def load_chunk_nn_dist(self, chunk_num):
        """
        Load neighbor distances for a chunk.

        Reads ``nearest_neighbors_dist_<chunk_num>.npz`` and returns the
        flattened distances (Angstrom) and offsets.

        Args:
            chunk_num (int): 1-based chunk number to load.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(flat_dist, offsets)`` where
            ``flat_dist`` is a 1-D float32 array of distances in Angstrom and
            ``offsets`` is a 1-D int64 array of length n_atoms + 1.

        Raises:
            FileNotFoundError: If the NPZ file is missing.
        """
        base_name = "nearest_neighbors_dist"
        filename = f"{base_name}_{chunk_num}.npz"
        full_path = os.path.join(self.directory, filename)
        if not os.path.isfile(full_path):
            raise FileNotFoundError(f"NN dist file not found: {full_path}")

        with np.load(full_path) as data:
            flat_dist = data['flat_dist']
            offsets = data['offsets']

        return flat_dist, offsets
    # -------------------------------------

    # -------------------------------------
    # MD sample
    def import_atomic_data(self, import_file, element_list, header_lines=9, ID_column=1, position_columns=[2,3,4], scale=1e-10, flush_size=100000000, override_directory=None):
        """
        Import a large text file of atoms and write chunked .npy outputs.

        Reads atomic positions and species from a text file, skipping a header,
        and streams them into fixed-size binary chunks for positions/species.
        Also computes the axis-aligned bounding box to infer sample dimensions
        and offset, and records the number of written chunks.

        The input line is split on whitespace. The species identifier is read
        from ``ID_column`` (0-based column index) and is expected to be a
        1-based integer ID; it is mapped to ``element_list[id-1]``. Positions
        are taken from ``position_columns`` and multiplied by
        ``scale/1e-10`` so they end up in the same units as the rest of the
        code (angstroms by default). With the default ``scale=1e-10``, values
        are unchanged.

        Args:
            import_file (str): Path to the input text file.
            element_list (list[str]): Map from 1-based species IDs in the file
                to element symbols or species labels.
            header_lines (int, optional): Number of header lines to skip.
                Defaults to 9.
            ID_column (int, optional): 0-based column index containing the
                1-based species ID. Defaults to 1.
            position_columns (list[int], optional): 0-based indices of x, y, z
                position columns. Defaults to [2, 3, 4].
            scale (float, optional): Conversion factor from input units to meters.
                Values are multiplied by ``scale/1e-10`` to convert to angstroms.
                Defaults to 1e-10.
            flush_size (int, optional): Number of atoms per written chunk.
                Defaults to 100_000_000.
            override_directory (str | None, optional): Directory to write files
                to instead of ``self.directory``. Defaults to None.

        Returns:
            None

        Raises:
            FileNotFoundError: If ``import_file`` does not exist.
            ValueError: If parsing fails due to malformed lines.

        Notes:
            - After completion, ``_chunk_total``, ``_dimensions``, ``_offset``,
              and ``_rotation`` are updated.
            - This function streams lines to bound memory usage on very large files.
        """
        chunk_num = 0  # running chunk counter

        # Track bounding box while streaming the file
        x_min = y_min = z_min = float('inf')
        x_max = y_max = z_max = float('-inf')

        # Bounded writer pool for async disk writes
        def _write_chunk(idx, pos_arr, spc_arr):
            self.write_chunk_positions(pos_arr, idx, override_directory=override_directory)
            self.write_chunk_species(spc_arr, idx, override_directory=override_directory)
            return idx

        writer = _ChunkWriter(_write_chunk, SAMPLE_WRITER_THREADS)

        # Determine which columns to read and their order in the output array
        scale_factor = float(scale / 1e-10)
        read_species = (ID_column != 0)
        if read_species:
            cols_to_read = list(position_columns) + [ID_column]
            element_arr = np.array(element_list)
        else:
            cols_to_read = list(position_columns)

        try:
            # Open and iterate in batches of up to flush_size rows
            with open(import_file, "r") as f:
                # Skip header lines at the top of the file
                for _ in range(header_lines):
                    if f.readline() == "":
                        raise ValueError(
                            f"import_atomic_data: {import_file} has fewer than "
                            f"{header_lines} header lines"
                        )

                rows_read = 0
                while True:
                    # Read up to flush_size rows with C-optimized parsing. At end
                    # of file loadtxt returns an empty array (and warns); a line
                    # it cannot parse raises ValueError, which is an error here.
                    try:
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", message=".*input contained no data.*")
                            raw_data = np.loadtxt(
                                f,
                                max_rows=flush_size,
                                usecols=cols_to_read,
                                dtype=np.float64,
                                ndmin=2
                            )
                    except ValueError as e:
                        raise ValueError(
                            f"import_atomic_data: malformed line in {import_file} "
                            f"after {rows_read} atoms: {e}"
                        ) from e

                    if raw_data.size == 0:
                        break

                    n_atoms = raw_data.shape[0]
                    rows_read += n_atoms

                    # Extract and scale positions (first 3 columns correspond to position_columns)
                    data_arr = (raw_data[:, :3] * scale_factor).astype(np.float32)

                    # Vectorized bounding box update
                    chunk_min = data_arr.min(axis=0)
                    chunk_max = data_arr.max(axis=0)
                    x_min = min(x_min, chunk_min[0])
                    y_min = min(y_min, chunk_min[1])
                    z_min = min(z_min, chunk_min[2])
                    x_max = max(x_max, chunk_max[0])
                    y_max = max(y_max, chunk_max[1])
                    z_max = max(z_max, chunk_max[2])

                    # Map species IDs to element labels
                    if read_species:
                        species_ids = raw_data[:, 3].astype(np.int32)
                        species_arr = element_arr[species_ids - 1]
                    else:
                        species_arr = np.full(n_atoms, element_list[0])

                    # Queue the write; the arrays are fresh per iteration
                    chunk_num += 1
                    writer.submit(chunk_num, data_arr, species_arr)

            # Every write must have completed before the chunk count is recorded
            writer.finish()
        finally:
            writer.close()

        # Record how many chunks were written to disk
        self._chunk_total = chunk_num
        # Persist the chunk count with the rest of the metadata so a reloaded
        # sample knows how many chunk files it has.
        self.write_sample_metadata()

        # Infer sample box dimensions from the bounding box
        self._dimensions = np.array([x_max - x_min,
                                     y_max - y_min,
                                     z_max - z_min], dtype=np.float32)

        # Center (offset) is the mid-point of the bounding box
        self._offset = np.array([(x_min + x_max) / 2.0,
                                 (y_min + y_max) / 2.0,
                                 (z_min + z_max) / 2.0], dtype=np.float32)

        # Set default rotation to identity
        self._rotation = np.eye(3)
    # -------------------------------------

    ## Static Functions
    # -------------------------------------
    # General
    @staticmethod
    def get_unit_corners():
        """
        Return the 8 corners of the unit cube as an (8, 3) float32 array.

        The ordering matches bit-coded vertices used elsewhere:
        index i has bits (x,y,z) taken from (i&1, (i>>1)&1, (i>>2)&1).
        This convention is consistent with the SAT C code for rebuilding corners.

        Returns:
            np.ndarray: Array of shape (8, 3) with values in {0, 1}.
        """
        # Corners of a unit axis-aligned box in the order expected by SAT code
        unit_corners = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1]], dtype=np.float32)
        return unit_corners
    
    @staticmethod
    def get_rotation(axis, angle):
        """
        Compute a 3x3 rotation matrix for a rotation about an axis.

        The input axis is normalized inside this function. The rotation follows
        the right-hand rule.

        Args:
            axis (array-like): Length-3 vector representing the rotation axis.
            angle (float): Rotation angle in radians.

        Returns:
            np.ndarray: 3x3 rotation matrix.
        """
        # Normalize axis to ensure a proper rotation basis
        axis = axis / np.linalg.norm(axis)
        c = np.cos(angle)
        s = np.sin(angle)
        d = 1.0 - c
        x, y, z = axis
        return np.array([[c + d*x*x,     d*x*y - z*s,   d*x*z + y*s],
                         [d*y*x + z*s,   c + d*y*y,     d*y*z - x*s],
                         [d*z*x - y*s,   d*z*y + x*s,   c + d*z*z]])
    
    @staticmethod
    def get_flat_grid(dimensions, use_gpu=False):
        """
        Create a flat grid of integer coordinates as an (N, 3) array.

        The grid spans [0..d0-1] x [0..d1-1] x [0..d2-1] in row-major order
        without materializing a full 3D tensor. Returned dtype is float32 to
        match downstream GPU code.

        Args:
            dimensions (array-like): Length-3 iterable of integers (d0, d1, d2).
            use_gpu (bool, optional): If True and CuPy is available, return a
                ``cp.ndarray``; otherwise return a ``np.ndarray``. Defaults to False.

        Returns:
            np.ndarray or cp.ndarray: Array of shape (d0*d1*d2, 3), dtype float32.

        Notes:
            This function uses repeat/tile to generate coordinates efficiently.
        """
        d0 = int(dimensions[0])
        d1 = int(dimensions[1])
        d2 = int(dimensions[2])

        if use_gpu and (cp is not None):
            # GPU path: build i, j, k using cp repeat/tile and stack
            ii = cp.repeat(cp.arange(d0, dtype=cp.float32), d1 * d2)
            jj = cp.tile(cp.repeat(cp.arange(d1, dtype=cp.float32), d2), d0)
            kk = cp.tile(cp.arange(d2, dtype=cp.float32), d0 * d1)
            return cp.stack((ii, jj, kk), axis=1)
        else:
            # CPU path: equivalent construction using NumPy
            ii = np.repeat(np.arange(d0, dtype=np.float32), d1 * d2)
            jj = np.tile(np.repeat(np.arange(d1, dtype=np.float32), d2), d0)
            kk = np.tile(np.arange(d2, dtype=np.float32), d0 * d1)
            return np.stack((ii, jj, kk), axis=1)

    def set_temperature_einstein(
        self,
        T_K,
        mass_amu=None,
        theta_E_K=None,
        species_mass_amu=None,
        species_theta_E_K=None,
        max_displacement=None,
        seed=40
    ):
        """
        Configure Einstein-model thermal displacements and enable temperature.

        Sets ``enable_temp=True`` and programs ``temp_params`` to use the
        Einstein model, where the random displacement variance is derived from
        temperature and oscillator frequency.

        You may specify either global values (``mass_amu``, ``theta_E_K``) or
        per-species dictionaries (``species_mass_amu``, ``species_theta_E_K``).
        If per-species dicts are provided and a ``chunk_number`` is later passed
        into ``apply_temperature``, the per-atom mass and theta_E will be looked
        up from the species data stored on disk.

        Args:
            T_K (float): Target temperature in kelvin.
            mass_amu (float | None): Global atomic mass in amu, used if per-species
                masses are not provided. Optional.
            theta_E_K (float | None): Global Einstein temperature (K), used if
                per-species values are not provided. Optional.
            species_mass_amu (dict[str, float] | None): Map species label -> mass.
            species_theta_E_K (dict[str, float] | None): Map species label -> theta_E.
            max_displacement (float | None): Optional per-axis clip in position units.
            seed (int, optional): Random seed for reproducibility. Defaults to 40.

        Returns:
            None

        Notes:
            - Default position unit is angstrom; override with
              ``set_position_unit_in_m`` if positions are in a different unit.
            - This function only configures parameters; displacements are applied
              when ``apply_temperature`` is called.
        """
        # Enable temperature-driven displacements via the Einstein model
        self.enable_temp = True
        self.temp_params = ['einstein', float(T_K), max_displacement, seed]

        # Save optional global fallbacks
        if mass_amu is not None:
            self._temp_mass_amu = float(mass_amu)
        if theta_E_K is not None:
            self._temp_theta_E_K = float(theta_E_K)

        # Save optional per-species overrides
        if species_mass_amu is not None:
            self._temp_species_mass_amu = dict(species_mass_amu)
        if species_theta_E_K is not None:
            self._temp_species_theta_E_K = dict(species_theta_E_K)

        # Default position unit is angstrom (1e-10 m) unless user overrides later
        if not hasattr(self, '_position_unit_in_m'):
            self._position_unit_in_m = 1.0e-10

    def set_temperature_debye(
        self,
        T_K,
        mass_amu=None,
        theta_D_K=None,
        max_displacement=None,
        seed=40
    ):
        """
        Configure Debye-model thermal displacements and enable temperature.

        Sets ``enable_temp=True`` and programs ``temp_params`` to use the
        Debye model, where the random displacement variance is derived from
        the Debye function integral for more accurate low-temperature behavior.

        Args:
            T_K (float): Target temperature in kelvin.
            mass_amu (float | None): Atomic mass in amu. Defaults to 28.0 if not provided.
            theta_D_K (float | None): Debye temperature (K). Defaults to 300.0 if not provided.
            max_displacement (float | None): Optional per-axis clip in position units.
            seed (int, optional): Random seed for reproducibility. Defaults to 40.

        Returns:
            None

        Notes:
            - Default position unit is angstrom; override with
              ``set_position_unit_in_m`` if positions are in a different unit.
            - The Debye model provides more accurate thermal displacement at low
              temperatures (T << theta_D) compared to the Einstein model.
            - At high temperatures, Debye and Einstein models converge.
        """
        # Enable temperature-driven displacements via the Debye model
        self.enable_temp = True
        self.temp_params = ['debye', float(T_K), max_displacement, seed]

        # Save optional global parameters
        if mass_amu is not None:
            self._temp_mass_amu = float(mass_amu)
        if theta_D_K is not None:
            self._temp_theta_D_K = float(theta_D_K)

        # Default position unit is angstrom (1e-10 m) unless user overrides later
        if not hasattr(self, '_position_unit_in_m'):
            self._position_unit_in_m = 1.0e-10

    def set_temperature_phonon(
        self,
        T_K,
        mass_amu,
        theta_D_K,
        n_modes=4096,
        q_min=None,
        number_density=None,
        max_displacement=None,
        seed=40
    ):
        """
        Configure correlated thermal displacements (isotropic Debye phonons).

        Each snapshot is a sum of plane-wave modes
            u(r) = sum_m a e_m cos(q_m . r + phi_m),
        |q_m| uniform in [q_min, q_D], directions, polarizations e_m and
        phases phi_m uniform, all drawn from ``seed`` only, so the field is
        continuous across chunks and pass 1 and pass 2 see the same atoms.
        Uniform |q| with equal amplitudes is the Debye spectrum: q^2 modes
        per shell times <|u_q|^2> ~ 1/omega^2 ~ 1/q^2.  The amplitude a sets
        <u_x^2> to the Debye value (zero-point motion included).  The thermal
        diffuse scattering is then ~ 1/q^2 around every Bragg peak, unlike the
        uncorrelated Einstein/Debye modes of ``apply_temperature``.

        Args:
            T_K (float): Temperature (K).
            mass_amu (float): Atomic mass (amu).
            theta_D_K (float): Debye temperature (K).
            n_modes (int): Modes per snapshot.
            q_min (float | None): Smallest |q| in 1/position unit; default
                2 pi / longest box edge.
            number_density (float | None): Atoms per position unit^3, for
                q_D = (6 pi^2 n)^(1/3); default from the stored chunks.
            max_displacement (float | None): Optional per-axis clip.
            seed (int): Snapshot seed (``temp_params[3]``).
        """
        self.enable_temp = True
        self.temp_params = ['phonon', float(T_K), max_displacement, seed]
        self._phonon_cfg = {"mass_amu": float(mass_amu), "theta_D_K": float(theta_D_K),
                            "n_modes": int(n_modes), "q_min": q_min,
                            "number_density": number_density}
        self._phonon_modes_cache = {}
        if not hasattr(self, '_position_unit_in_m'):
            self._position_unit_in_m = 1.0e-10

    @staticmethod
    def debye_msd_m2(T_K, mass_amu, theta_D_K):
        """<u_x^2> per Cartesian component (m^2), Debye model with zero-point motion."""
        hbar, k_B, amu = 1.054571817e-34, 1.380649e-23, 1.66053906660e-27
        m = mass_amu * amu
        if T_K <= 0.0:
            return 3.0 * hbar ** 2 / (4.0 * m * k_B * theta_D_K)
        x = theta_D_K / T_K
        from scipy.integrate import quad
        phi = quad(lambda t: t / np.expm1(t) if t > 1e-12 else 1.0, 0.0, x, limit=200)[0] / x
        return 3.0 * hbar ** 2 * T_K / (m * k_B * theta_D_K ** 2) * (phi + 0.25 * x)

    def thermal_msd(self):
        """<u_x^2> per component in position units^2 of the configured thermal model (0 when off)."""
        if not getattr(self, 'enable_temp', False):
            return 0.0
        mode = str(self.temp_params[0]).lower()
        unit = getattr(self, '_position_unit_in_m', 1e-10)
        if mode in ('gaussian', 'normal'):
            return float(self.temp_params[1]) ** 2
        if mode == 'phonon':
            c = self._phonon_cfg
            return self.debye_msd_m2(float(self.temp_params[1]), c["mass_amu"], c["theta_D_K"]) / unit ** 2
        if mode in ('einstein', 'temperature', 'kelvin'):
            hbar, k_B, amu = 1.054571817e-34, 1.380649e-23, 1.66053906660e-27
            m = getattr(self, '_temp_mass_amu', 28.0) * amu
            om = k_B * getattr(self, '_temp_theta_E_K', 300.0) / hbar
            T = float(self.temp_params[1])
            coth = 1.0 if T <= 0 else 1.0 / np.tanh(hbar * om / (2 * k_B * T))
            return hbar / (2 * m * om) * coth / unit ** 2
        raise ValueError(f"thermal_msd: unsupported model {mode}")

    def _phonon_modes(self, seed):
        """(q (Nm, 3), a e (Nm, 3), phi (Nm,)) float64 of one snapshot."""
        key = int(seed) if seed is not None else None
        cache = getattr(self, '_phonon_modes_cache', {})
        if key is not None and key in cache:
            return cache[key]
        c = self._phonon_cfg
        rng = np.random.default_rng([0 if key is None else key, 7919])
        n = c["number_density"]
        if n is None:
            n_tot = sum(self.chunk_atom_count(i) for i in range(1, int(self.chunk_total or 0) + 1))
            n = n_tot / float(np.prod(np.asarray(self.dimensions, dtype=np.float64)))
        q_D = (6.0 * np.pi ** 2 * n) ** (1.0 / 3.0)
        q_min = c["q_min"] if c["q_min"] is not None else 2.0 * np.pi / float(np.max(self.dimensions))
        nm = c["n_modes"]
        msd = self.thermal_msd()
        qm = rng.uniform(q_min, q_D, nm)
        d = rng.standard_normal((nm, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        e = rng.standard_normal((nm, 3))
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        a = np.sqrt(6.0 * msd / nm)
        out = (d * qm[:, None], a * e, rng.uniform(0.0, 2.0 * np.pi, nm))
        if key is not None:
            cache[key] = out
            self._phonon_modes_cache = cache
        self._phonon_info = {"q_D": q_D, "q_min": q_min, "msd": msd, "n": n, "n_modes": nm}
        return out

    _PHONON_KERNEL = None

    def _phonon_displacement(self, positions, seed):
        """Mode sum at the given positions (same backend and dtype as ``positions``)."""
        q, A, ph = self._phonon_modes(seed)
        on_dev = (cp is not None) and isinstance(positions, cp.ndarray)
        n = int(positions.shape[0])
        if cp is not None:
            if sample._PHONON_KERNEL is None:
                sample._PHONON_KERNEL = cp.RawKernel(r'''
                extern "C" __global__ void phonon_sum(
                    const double* __restrict__ p, const int n,
                    const double* __restrict__ q, const double* __restrict__ A,
                    const double* __restrict__ ph, const int nm, double* __restrict__ u)
                {
                    const int i = blockIdx.x * blockDim.x + threadIdx.x;
                    if (i >= n) return;
                    const double x = p[3*i], y = p[3*i+1], z = p[3*i+2];
                    double sx = 0.0, sy = 0.0, sz = 0.0;
                    for (int m = 0; m < nm; ++m) {
                        double a = q[3*m] * x + q[3*m+1] * y + q[3*m+2] * z + ph[m];
                        a -= 6.283185307179586 * floor(a * 0.15915494309189535);
                        const double c = (double)cosf((float)a);
                        sx += A[3*m] * c; sy += A[3*m+1] * c; sz += A[3*m+2] * c;
                    }
                    u[3*i] = sx; u[3*i+1] = sy; u[3*i+2] = sz;
                }''', 'phonon_sum')
            p = cp.ascontiguousarray(cp.asarray(positions), dtype=cp.float64)
            u = cp.empty_like(p)
            qd, Ad, phd = cp.asarray(q), cp.asarray(A), cp.asarray(ph)
            blk = 256
            sample._PHONON_KERNEL(((n + blk - 1) // blk,), (blk,),
                                  (p, np.int32(n), qd, Ad, phd, np.int32(q.shape[0]), u))
            u = u.astype(positions.dtype)
            return u if on_dev else cp.asnumpy(u)
        u = np.zeros((n, 3), dtype=np.float64)
        p = np.asarray(positions, dtype=np.float64)
        for s in range(0, n, 4096):
            arg = p[s:s + 4096] @ q.T + ph[None, :]
            u[s:s + 4096] = np.cos(arg) @ A
        return u.astype(positions.dtype)

    def set_thermal_expansion(
        self,
        alpha=None,
        alpha_xyz=None,
        T_ref=300.0
    ):
        """
        Configure thermal expansion coefficient(s).

        Thermal expansion scales positions by factor (1 + α * ΔT) where ΔT = T - T_ref.
        Can use either isotropic (single α) or anisotropic (αx, αy, αz) expansion.

        Args:
            alpha (float | None): Isotropic linear expansion coefficient (1/K).
                Typical values: ~1e-5 for metals, ~1e-6 for ceramics.
            alpha_xyz (array-like | None): Anisotropic expansion [αx, αy, αz] (1/K).
                If provided, overrides isotropic alpha.
            T_ref (float): Reference temperature in Kelvin. Default 300 K (room temp).
                Expansion is calculated as ΔT = T_current - T_ref.

        Returns:
            None

        Notes:
            - Thermal expansion is applied during chunk loading if enable_temp is True.
            - Expansion is applied before thermal vibrations.
            - For most materials, α is in the range 1e-6 to 1e-5 per Kelvin.
        """
        self._thermal_expansion_enabled = True
        self._thermal_expansion_T_ref = float(T_ref)

        if alpha_xyz is not None:
            self._thermal_expansion_alpha_xyz = np.array(alpha_xyz, dtype=np.float64)
            self._thermal_expansion_alpha = None
        elif alpha is not None:
            self._thermal_expansion_alpha = float(alpha)
            self._thermal_expansion_alpha_xyz = None

    def apply_thermal_expansion(self, positions, T_K):
        """
        Apply thermal expansion to positions.

        Scales positions relative to sample center by (1 + α * ΔT) where ΔT = T_K - T_ref.
        Supports both isotropic and anisotropic expansion.

        The expansion formula is: p_new = center + (p_old - center) * scale
        This ensures atoms expand uniformly from the sample center, not from the origin.

        Args:
            positions (np.ndarray or cp.ndarray): Array of shape (N, 3).
            T_K (float): Current temperature in Kelvin.

        Returns:
            np.ndarray or cp.ndarray: Scaled positions of the same shape and backend.

        Notes:
            - If thermal expansion is not enabled, returns positions unchanged.
            - Expansion is relative to self.offset (sample center), not origin.
            - Isotropic: all coordinates scaled by same factor.
            - Anisotropic: each axis (x, y, z) scaled by different factor.
        """
        if not getattr(self, '_thermal_expansion_enabled', False):
            return positions

        T_ref = getattr(self, '_thermal_expansion_T_ref', 300.0)
        dT = T_K - T_ref

        # Determine backend (NumPy vs CuPy)
        use_cp = (cp is not None) and isinstance(positions, cp.ndarray)
        xp = cp if use_cp else np

        # Expand from the sample CENTER (self.offset), not the origin
        # This ensures uniform expansion regardless of sample position
        center = xp.asarray(self.offset, dtype=xp.float64)

        alpha_xyz = getattr(self, '_thermal_expansion_alpha_xyz', None)
        alpha = getattr(self, '_thermal_expansion_alpha', None)

        if alpha_xyz is not None:
            # Anisotropic: different scaling per axis
            alpha_arr = xp.asarray(alpha_xyz, dtype=xp.float64)
            scale = 1.0 + alpha_arr * dT  # Shape (3,)
            return center + (positions - center) * scale
        elif alpha is not None:
            # Isotropic: uniform scaling
            scale = 1.0 + alpha * dT
            return center + (positions - center) * scale

        return positions

    def set_position_unit_in_m(self, unit_in_m):
        """
        Set the conversion factor from the position unit to meters.

        This affects the Einstein-model conversion from mean-square displacement
        in meters^2 to the position units of your arrays.

        Args:
            unit_in_m (float): Number of meters represented by 1 position unit
                in your arrays (e.g., 1e-10 for angstrom, 1e-9 for nanometer).

        Returns:
            None
        """
        # Store the unit scale so apply_temperature can convert correctly
        self._position_unit_in_m = float(unit_in_m)

    def apply_temperature(
        self,
        positions,
        distribution='gaussian',
        sigma=0.25,
        max_displacement=1,
        seed=40,
        chunk_number=None
    ):
        """
        Apply random displacements to positions using a chosen distribution.

        Three modes are supported:

        1) ``distribution='gaussian'``:
           - ``sigma`` is the standard deviation in position units.
        2) ``distribution='einstein'``:
           - ``sigma`` is interpreted as temperature in kelvin.
           - The per-atom Gaussian width is computed from the Einstein model:
             <x^2> = (hbar / (2 m omega)) * coth(hbar*omega / (2 k_B T)),
             with omega = k_B * theta_E / hbar.
           - If per-species mass and theta_E were configured with
             ``set_temperature_einstein`` and ``chunk_number`` is provided, the
             correct per-atom parameters are used by reading species for that chunk.
        3) ``distribution='debye'``:
           - ``sigma`` is interpreted as temperature in kelvin.
           - Uses the Debye model with the Debye function integral:
             <u^2> = (9 hbar^2 / m k_B theta_D) * [D_3(theta_D/T) * (T/theta_D) + 1/4]
           - More accurate than Einstein at low temperatures (T << theta_D).
           - Configure with ``set_temperature_debye``.

        Args:
            positions (np.ndarray or cp.ndarray): Array of shape (N, 3).
            distribution (str, optional): 'gaussian', 'einstein', or 'debye'.
                Defaults to 'gaussian'.
            sigma (float, optional): Stddev (gaussian) or temperature K (einstein/debye).
                Defaults to 0.25.
            max_displacement (float | None, optional): Optional per-axis clip on
                the displacement magnitude. Defaults to 1.
            seed (int | None, optional): Root seed of the displacement field.
                Each chunk draws from its own stream keyed on (seed,
                chunk_number), so the same chunk always gets the same
                displacements and different chunks get different ones. None
                draws a fresh root on every call. Defaults to 40.
            chunk_number (int | None, optional): Chunk index; keys the random
                stream and, when per-species Einstein parameters are
                configured, selects the species array to read.

        Returns:
            np.ndarray or cp.ndarray: Displaced positions of the same shape,
            dtype and backend.

        Raises:
            ValueError: If an unknown ``distribution`` is provided.

        Notes:
            - Backend (NumPy vs CuPy) is inferred from ``positions`` type.
            - The global NumPy/CuPy random state is not touched.
            - If ``T_K <= 0`` in Einstein/Debye mode, only zero-point motion is applied.
        """
        # Select backend based on input array type
        use_cp = (cp is not None) and isinstance(positions, cp.ndarray)
        xp = cp if use_cp else np

        rng = self._thermal_rng(seed, chunk_number, use_cp)

        # Mode 1: plain Gaussian displacements with a single sigma
        if isinstance(distribution, str) and distribution.lower() in ('gaussian', 'normal'):
            displacements = rng.standard_normal(size=positions.shape, dtype=positions.dtype)
            displacements *= float(sigma)
            if (max_displacement is not None) and (max_displacement > 0.0):
                xp.clip(displacements, -max_displacement, max_displacement, out=displacements)
            return positions + displacements

        # Mode 2: Einstein-model temperature-driven displacements
        if isinstance(distribution, str) and distribution.lower() in ('einstein', 'temperature', 'kelvin'):
            # Treat sigma as temperature in kelvin in this mode
            T_K = float(sigma)

            # Conversion from position units to meters (default assumes angstroms)
            pos_unit_m = getattr(self, '_position_unit_in_m', 1e-10)

            # Physical constants (SI)
            k_B = 1.380649e-23
            hbar = 1.054571817e-34
            amu_to_kg = 1.66053906660e-27

            N = int(positions.shape[0])

            # Resolve per-atom mass and theta_E (per-species if configured)
            masses_amu = None
            thetaE_K = None

            have_per_species = (
                hasattr(self, '_temp_species_mass_amu') and
                hasattr(self, '_temp_species_theta_E_K') and
                (self._temp_species_mass_amu is not None) and
                (self._temp_species_theta_E_K is not None) and
                (chunk_number is not None)
            )

            if have_per_species:
                # Resolve the species labels once and gather per-atom values
                # through the inverse index instead of looping over atoms
                species = np.asarray(self.load_chunk_species(chunk_number, use_gpu=False))
                if species.shape[0] != N:
                    raise ValueError(
                        f"chunk {chunk_number}: {species.shape[0]} species for {N} positions"
                    )
                m_default = getattr(self, '_temp_mass_amu', 28.0)
                th_default = getattr(self, '_temp_theta_E_K', 300.0)

                labels, inverse = np.unique(species.astype(str), return_inverse=True)
                mass_table = np.array(
                    [self._temp_species_mass_amu.get(str(k), m_default) for k in labels],
                    dtype=np.float64)
                theta_table = np.array(
                    [self._temp_species_theta_E_K.get(str(k), th_default) for k in labels],
                    dtype=np.float64)
                masses_amu = mass_table[inverse.reshape(-1)]
                thetaE_K = theta_table[inverse.reshape(-1)]
            else:
                # Use global values (with safe fallbacks) for all atoms
                m_default = getattr(self, '_temp_mass_amu', 28.0)
                th_default = getattr(self, '_temp_theta_E_K', 300.0)
                masses_amu = np.full(N, m_default, dtype=np.float64)
                thetaE_K = np.full(N, th_default, dtype=np.float64)

            # Move to the active backend and compute omega from theta_E
            m_kg = xp.asarray(masses_amu, dtype=xp.float64) * amu_to_kg
            thetaE_K = xp.asarray(thetaE_K, dtype=xp.float64)
            omega = (k_B * thetaE_K) / hbar

            # Compute coth term robustly; handle T_K <= 0 by zero-point motion
            if T_K <= 0.0:
                coth_z = xp.ones_like(omega, dtype=xp.float64)
            else:
                z = (hbar * omega) / (2.0 * k_B * T_K)
                small = z < 1.0e-6
                coth_series = (1.0 / z) + (z / 3.0)
                coth_exact = 1.0 / xp.tanh(z)
                coth_z = xp.where(small, coth_series, coth_exact)

            # Mean-square displacement in meters^2, then convert to position units
            msd_m2 = (hbar / (2.0 * m_kg * omega)) * coth_z
            sigma_units = xp.sqrt(msd_m2) / pos_unit_m  # per-atom sigma in position units

            # Draw per-atom Gaussian noise and cast to match input dtype
            rand = rng.standard_normal(size=positions.shape)
            displacements = rand * sigma_units.reshape(-1, 1)
            displacements = displacements.astype(positions.dtype, copy=False)

            # Optionally clip each coordinate
            if (max_displacement is not None) and (max_displacement > 0.0):
                xp.clip(displacements, -max_displacement, max_displacement, out=displacements)

            return positions + displacements

        # Mode 3: Debye-model temperature-driven displacements
        if isinstance(distribution, str) and distribution.lower() == 'debye':
            # Treat sigma as temperature in kelvin in this mode
            T_K = float(sigma)

            # Conversion from position units to meters (default assumes angstroms)
            pos_unit_m = getattr(self, '_position_unit_in_m', 1e-10)

            # Physical constants (SI)
            k_B = 1.380649e-23
            hbar = 1.054571817e-34
            amu_to_kg = 1.66053906660e-27

            N = int(positions.shape[0])

            # Get global mass and Debye temperature (with safe fallbacks)
            m_default = getattr(self, '_temp_mass_amu', 28.0)
            theta_D = getattr(self, '_temp_theta_D_K', 300.0)

            # Convert mass to kg
            m_kg = m_default * amu_to_kg

            # Debye model mean-square displacement formula:
            # <u^2> = (9 hbar^2 / m k_B theta_D) * [D_3(x)/x + 1/4]
            # where x = theta_D / T and D_3(x) = (3/x^3) * integral_0^x t^3/(e^t - 1) dt
            #
            # Simplified form:
            # <u^2> = (9 hbar^2 / m k_B theta_D) * [phi(x) + 1/4]
            # where phi(x) = D_3(x)/x = (3/x^4) * integral_0^x t^3/(e^t - 1) dt

            # Compute the prefactor (units: m^2 / K)
            prefactor = (9.0 * hbar * hbar) / (m_kg * k_B * theta_D)

            # Compute the Debye integral contribution
            if T_K <= 0.0:
                # Zero-point motion only: phi(infinity) -> 0, so just 1/4 term
                phi_term = 0.0
            else:
                x = theta_D / T_K
                # Compute phi(x) = (3/x^4) * integral_0^x t^3/(e^t - 1) dt
                # Use scipy.integrate.quad for numerical integration
                from scipy.integrate import quad

                def debye_integrand(t):
                    if t < 1e-10:
                        # Taylor expansion near t=0: t^3/(e^t - 1) ~ t^2
                        return t * t
                    return (t * t * t) / (np.exp(t) - 1.0)

                if x > 50.0:
                    # For very large x, use the known limit: integral -> pi^4/15
                    # phi(x) = (3/x^4) * (pi^4/15) for x -> infinity
                    integral_val = (np.pi ** 4) / 15.0
                else:
                    integral_val, _ = quad(debye_integrand, 0, x, limit=100)

                phi_term = (3.0 / (x ** 4)) * integral_val

            # Mean-square displacement in m^2
            msd_m2 = prefactor * (phi_term + 0.25)

            # Convert to position units (sigma per atom)
            sigma_units = np.sqrt(msd_m2) / pos_unit_m

            # Draw Gaussian noise and scale by sigma
            rand = rng.standard_normal(size=positions.shape)
            displacements = rand * sigma_units
            displacements = displacements.astype(positions.dtype, copy=False)

            # Optionally clip each coordinate
            if (max_displacement is not None) and (max_displacement > 0.0):
                xp.clip(displacements, -max_displacement, max_displacement, out=displacements)

            return positions + displacements

        # Mode 4: correlated Debye phonons (set_temperature_phonon)
        if isinstance(distribution, str) and distribution.lower() == 'phonon':
            displacements = self._phonon_displacement(positions, seed)
            if (max_displacement is not None) and (max_displacement > 0.0):
                xp.clip(displacements, -max_displacement, max_displacement, out=displacements)
            return positions + displacements

        # Anything else is unsupported
        raise ValueError("Unknown distribution: {}".format(distribution))

    @staticmethod
    def _thermal_rng(seed, chunk_number, use_cp):
        """
        Local random generator for the thermal displacements of one chunk.

        Args:
            seed (int | None): Root seed; None draws fresh entropy.
            chunk_number (int | None): Chunk index mixed into the stream key.
            use_cp (bool): Return a CuPy generator instead of a NumPy one.

        Returns:
            np.random.Generator or cp.random.Generator.
        """
        root = np.random.SeedSequence().entropy if seed is None else int(seed)
        key = [root] if chunk_number is None else [root, int(chunk_number)]
        seq = np.random.SeedSequence(key)
        if use_cp:
            return cp.random.default_rng(seq)
        return np.random.default_rng(seq)
    # -------------------------------------
        
    # -------------------------------------
    # Sample generation
    @staticmethod    
    def compile_parallelepipeds_intersect_batch_cffi():
        """
        Compile the CFFI SAT intersection batch function.

        Builds and verifies a small C module implementing a 15-axis Separating
        Axis Theorem (SAT) test for parallelepipeds. The compiled module
        exposes:

            int check_parallelepipeds_intersect_batch(
                const double *all_pts1,
                const double *pts2,
                double eps,
                int n,
                int *out_intersect
            );

        where each shape is represented by 8 corners (24 doubles). The function
        returns an FFI object and the compiled module handle.

        Returns:
            tuple[FFI, <cffi.verifier.VerifiedModule>]: ``(ffi_obj, compiled_module)``

        Notes:
            - The corner ordering must match ``get_unit_corners``.
            - ``eps`` is used to skip near-degenerate axes in the SAT test.
        """
        # C source implementing dot/cross helpers, projection, interval overlap,
        # single-shape SAT, and a batch wrapper over n shapes.
        c_source = r'''
        #include <math.h>
        #include <stdlib.h> // for malloc/free if needed
        // Dot product
        static double dot3(const double *a, const double *b){
            return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
        }

        // Cross product out = a x b
        static void cross3(const double *a, const double *b, double *out){
            out[0] = a[1]*b[2] - a[2]*b[1];
            out[1] = a[2]*b[0] - a[0]*b[2];
            out[2] = a[0]*b[1] - a[1]*b[0];
        }

        // Norm of a 3D vector
        static double norm3(const double *v){
            return sqrt(dot3(v,v));
        }

        // Project 8 points onto an axis
        // out[0] = min, out[1] = max of the projection
        static void project_points(const double *pts8x3, const double *axis, double eps, double *out){
            double axis_len = norm3(axis);
            if(axis_len < eps){
                // Degenerate axis -> all points project to zero
                out[0] = 0.0; 
                out[1] = 0.0;
                return;
            }
            double ax[3] = { axis[0]/axis_len, axis[1]/axis_len, axis[2]/axis_len };

            double val = dot3(pts8x3, ax); // first corner
            double minv = val, maxv = val;
            for(int i=1; i<8; i++){
                val = dot3(pts8x3 + 3*i, ax);
                if(val < minv) minv = val;
                if(val > maxv) maxv = val;
            }
            out[0] = minv;
            out[1] = maxv;
        }

        // Check if intervals [a0,a1] and [b0,b1] overlap
        static int intervals_overlap(const double *a, const double *b){
            // If one interval is strictly to the left of the other, no overlap
            if(a[1] < b[0] || b[1] < a[0]) 
                return 0;
            return 1;
        }

        // single_intersect: checks intersection for one pair of parallelepipeds
        // pts1, pts2 each has 8 corners -> 24 doubles
        static int single_intersect(const double *pts1, const double *pts2, double eps)
        {
            // 1) Identify shape1 edges from the known corner ordering
            //    c1 = pts1[0], e1 = pts1[1] - pts1[0], e2 = pts1[2] - pts1[0], e3 = pts1[3] - pts1[0].
            double c1[3]  = { pts1[0], pts1[1], pts1[2] };
            double e1[3]  = { pts1[3] - c1[0], pts1[4] - c1[1], pts1[5] - c1[2] };
            double e2[3]  = { pts1[6] - c1[0], pts1[7] - c1[1], pts1[8] - c1[2] };
            double e3[3]  = { pts1[9] - c1[0], pts1[10] - c1[1], pts1[11] - c1[2] };

            // 2) Identify shape2 edges similarly
            double c2[3]  = { pts2[0], pts2[1], pts2[2] };
            double f1[3]  = { pts2[3] - c2[0], pts2[4] - c2[1], pts2[5] - c2[2] };
            double f2[3]  = { pts2[6] - c2[0], pts2[7] - c2[1], pts2[8] - c2[2] };
            double f3[3]  = { pts2[9] - c2[0], pts2[10] - c2[1], pts2[11] - c2[2] };

            // 3) Rebuild all 8 corners for shape1
            //    shape1[i] = c1 + alpha1 * e1 + alpha2 * e2 + alpha3 * e3,
            //    where alphaN is either 0 or 1. The corner ordering matches get_unit_corners().
            double shape1[24];
            for(int i=0; i<8; i++){
                int a1 = (i & 1) ? 1 : 0; // bit 0
                int a2 = (i & 2) ? 1 : 0; // bit 1
                int a3 = (i & 4) ? 1 : 0; // bit 2
                shape1[3*i + 0] = c1[0] + a1*e1[0] + a2*e2[0] + a3*e3[0];
                shape1[3*i + 1] = c1[1] + a1*e1[1] + a2*e2[1] + a3*e3[1];
                shape1[3*i + 2] = c1[2] + a1*e1[2] + a2*e2[2] + a3*e3[2];
            }

            // 4) Rebuild all 8 corners for shape2
            double shape2[24];
            for(int i=0; i<8; i++){
                int a1 = (i & 1) ? 1 : 0;
                int a2 = (i & 2) ? 1 : 0;
                int a3 = (i & 4) ? 1 : 0;
                shape2[3*i + 0] = c2[0] + a1*f1[0] + a2*f2[0] + a3*f3[0];
                shape2[3*i + 1] = c2[1] + a1*f1[1] + a2*f2[1] + a3*f3[1];
                shape2[3*i + 2] = c2[2] + a1*f1[2] + a2*f2[2] + a3*f3[2];
            }

            // 5) Compute the 15 candidate axes:
            //    -- 3 face normals from shape1
            //    -- 3 face normals from shape2
            //    -- 9 cross products of edges from shape1 x edges from shape2

            // shape1 face normals
            double n1[3], n2[3], n3[3];
            cross3(e1, e2, n1);
            cross3(e2, e3, n2);
            cross3(e3, e1, n3);

            // shape2 face normals
            double m1[3], m2[3], m3[3];
            cross3(f1, f2, m1);
            cross3(f2, f3, m2);
            cross3(f3, f1, m3);

            double edges1[3][3] = {{e1[0], e1[1], e1[2]},
                                   {e2[0], e2[1], e2[2]},
                                   {e3[0], e3[1], e3[2]}};
            double edges2[3][3] = {{f1[0], f1[1], f1[2]},
                                   {f2[0], f2[1], f2[2]},
                                   {f3[0], f3[1], f3[2]}};

            double axes[15][3];
            int axisCount = 0;

            // shape1 face normals
            axes[axisCount][0] = n1[0]; axes[axisCount][1] = n1[1]; axes[axisCount][2] = n1[2]; axisCount++;
            axes[axisCount][0] = n2[0]; axes[axisCount][1] = n2[1]; axes[axisCount][2] = n2[2]; axisCount++;
            axes[axisCount][0] = n3[0]; axes[axisCount][1] = n3[1]; axes[axisCount][2] = n3[2]; axisCount++;

            // shape2 face normals
            axes[axisCount][0] = m1[0]; axes[axisCount][1] = m1[1]; axes[axisCount][2] = m1[2]; axisCount++;
            axes[axisCount][0] = m2[0]; axes[axisCount][1] = m2[1]; axes[axisCount][2] = m2[2]; axisCount++;
            axes[axisCount][0] = m3[0]; axes[axisCount][1] = m3[1]; axes[axisCount][2] = m3[2]; axisCount++;

            // cross products of edges
            for(int i=0; i<3; i++){
                for(int j=0; j<3; j++){
                    double c12[3];
                    cross3(edges1[i], edges2[j], c12);
                    double len_c12 = norm3(c12);
                    if(len_c12 > eps){  // skip near-degenerate
                        axes[axisCount][0] = c12[0];
                        axes[axisCount][1] = c12[1];
                        axes[axisCount][2] = c12[2];
                        axisCount++;
                    }
                }
            }

            // 6) Run the SAT test
            double proj1[2], proj2[2];
            for(int a=0; a<axisCount; a++){
                project_points(shape1, axes[a], eps, proj1);
                project_points(shape2, axes[a], eps, proj2);
                if(!intervals_overlap(proj1, proj2)){
                    // Found a separating axis -> no intersection
                    return 0;
                }
            }
            // No separating axis found => shapes intersect
            return 1;
        }

        // --------------------------------------------------------------------
        // BATCH function: parallelepipeds_intersect for n parallelepipeds
        // all_pts1: length 24*n (each block of 8 corners = 24 floats)
        // pts2    : just one shape of 8 corners = 24 floats
        // out_intersect[i] = 0 or 1
        // --------------------------------------------------------------------
        int check_parallelepipeds_intersect_batch(
            const double *all_pts1,
            const double *pts2,
            double eps,
            int n,
            int *out_intersect
        )
        {
            for(int i=0; i<n; i++){
                const double *shape_i = all_pts1 + 24*i; 
                out_intersect[i] = single_intersect(shape_i, pts2, eps);
            }
            return 0; // success
        }
        '''
        # Define the C function signature for the FFI layer
        ffi_obj = FFI()
        ffi_obj.cdef("""int check_parallelepipeds_intersect_batch(
            const double *all_pts1,
            const double *pts2,
            double eps,
            int n,
            int *out_intersect);
        """)

        # Compile and link the C code at runtime with optimization enabled
        C_mod = hardware.cffi_verify(ffi_obj, c_source, "check_parallelepipeds_intersect_batch",
                                     extra_compile_args=hardware.cffi_compile_args(), libraries=[])

        # Return both the FFI handle and the compiled module (used to call the function)
        return ffi_obj, C_mod
    # -------------------------------------
    
    # -------------------------------------
    # KNN search
    @staticmethod
    def build_cell_list_count_kernel():
        """
        Build and return the CUDA kernel that counts items per cell.

        Compiles a CUDA C kernel that:
        1) Computes a cell index for each point given an axis-aligned bounding
           box and uniform cubic cell size.
        2) Atomically increments the per-cell count.
        3) Writes the per-point cell index for use in a second pass.

        Returns:
            cupy.cuda.function.Function: Compiled CUDA kernel function
            ``cell_list_count_kernel`` ready to launch.

        Notes:
            - Requires CuPy with NVCC toolchain available.
            - The kernel expects positions as a flat float32 array shaped (N, 3).
        """
        _cell_list_count_kernel = r'''
        extern "C" __global__
        void cell_list_count_kernel(const float* __restrict__ positions,
                                    const float* __restrict__ bounding_box_min,
                                    const float* __restrict__ inv_cell_size,
                                    const int nx, const int ny, const int nz,
                                    int* __restrict__ cell_indices_out,
                                    int* __restrict__ cell_counts,
                                    const int N)
        {
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            if (idx >= N) return;

            // Read particle position
            float px = positions[3*idx + 0];
            float py = positions[3*idx + 1];
            float pz = positions[3*idx + 2];

            // Shift relative to bounding_box_min
            px -= bounding_box_min[0];
            py -= bounding_box_min[1];
            pz -= bounding_box_min[2];

            // Compute cell indices in each dimension
            int cx = (int)floorf(px * inv_cell_size[0]);
            int cy = (int)floorf(py * inv_cell_size[1]);
            int cz = (int)floorf(pz * inv_cell_size[2]);

            // Clamp to valid cell range just in case of numeric issues
            if (cx < 0) cx = 0; else if (cx >= nx) cx = nx - 1;
            if (cy < 0) cy = 0; else if (cy >= ny) cy = ny - 1;
            if (cz < 0) cz = 0; else if (cz >= nz) cz = nz - 1;

            // 1D cell index
            int cell_id = cz * (nx * ny) + cy * nx + cx;

            cell_indices_out[idx] = cell_id;

            // Use atomicAdd to increment cell_counts
            atomicAdd(&cell_counts[cell_id], 1);
        }
        '''
        # Build the raw CUDA module and fetch the kernel entry point
        kernel_module = hardware.raw_module(_cell_list_count_kernel)
        return kernel_module.get_function('cell_list_count_kernel')

    @staticmethod
    def build_cell_list_fill_kernel():
        """
        Build and return the CUDA kernel that fills sorted cell lists.

        Compiles a CUDA C kernel that:
        1) Uses the per-point cell index to place each point into a compact,
           cell-contiguous array using atomic adds on a per-cell write pointer.
        2) Writes both sorted positions and the original point indices.

        Returns:
            cupy.cuda.function.Function: Compiled CUDA kernel function
            ``cell_list_fill_kernel`` ready to launch.

        Notes:
            - Expects that ``cell_offsets`` already contains the starting offsets
              for each cell (usually the exclusive prefix sum of counts).
        """
        _cell_list_fill_kernel = r'''
        extern "C" __global__
        void cell_list_fill_kernel(const float* __restrict__ positions,
                                const int* __restrict__ cell_indices,
                                const int* __restrict__ cell_offsets,
                                float* __restrict__ sorted_positions,
                                int* __restrict__ sorted_indices,
                                const int N)
        {
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            if (idx >= N) return;

            int cell_id = cell_indices[idx];

            // The offset for this cell is cell_offsets[cell_id].
            // We then use an atomicAdd to find the correct slot.
            int pos = atomicAdd((int*)&cell_offsets[cell_id], 1);

            sorted_positions[3*pos + 0] = positions[3*idx + 0];
            sorted_positions[3*pos + 1] = positions[3*idx + 1];
            sorted_positions[3*pos + 2] = positions[3*idx + 2];
            sorted_indices[pos] = idx;  // keep track of original (unsorted) index
        }
        '''
        # Build the raw CUDA module and fetch the kernel entry point
        kernel_module = hardware.raw_module(_cell_list_fill_kernel)
        return kernel_module.get_function('cell_list_fill_kernel')
    # -------------------------------------
        
    ## Main Functions
    # -------------------------------------
    # General
    def zero_sample_position(self, use_gpu=True):
        """
        Center all atom positions by subtracting the current offset.

        Reloads each chunk, subtracts ``self.offset`` from every position, and
        writes them back to disk. Finally sets ``self._offset`` to zeros.

        Args:
            use_gpu (bool, optional): If True and CuPy is available, load and
                process chunks on GPU before saving back to CPU. Defaults to True.

        Raises:
            ValueError: If ``_offset`` or ``_chunk_total`` is not initialized.

        Returns:
            None
        """
        # Validate that offset and chunk count are known
        if self._offset is None:
            raise ValueError("Offset is not initialized. Please set self._offset or load metadata first.")

        if self._chunk_total is None:
            raise ValueError("Chunk total is not initialized. Please generate sample or import atoms first.")
        
        # Cache offset as float32 for consistent arithmetic
        offset_np = self.offset.astype(np.float32)

        for i in range(self.chunk_total):
            # Load the stored positions (1-based chunk files), without thermal effects
            positions_chunk = self.load_chunk_positions(i + 1, use_gpu=use_gpu, raw=True)

            if cp is not None and isinstance(positions_chunk, cp.ndarray):
                # GPU path: subtract offset on device, then bring to host for writing
                positions_chunk -= cp.array(offset_np)
                positions_chunk_cpu = positions_chunk.get()
                self.write_chunk_positions(positions_chunk_cpu, i + 1)
            else:
                # CPU path
                positions_chunk -= offset_np
                self.write_chunk_positions(positions_chunk, i + 1)

        # Reset offset to the origin
        self._offset = np.zeros(3, dtype=np.float32)
        print("All atomic positions re-centered. Offset is now [0, 0, 0].")
        
    def zero_sample_rotation(self, use_gpu=True):
        """
        Remove the current global rotation from all atom positions.

        Reloads each chunk and applies the inverse of ``self._rotation``. The
        stored rotation R is active on row-vector positions, p' = p @ R.T, so
        the inverse is p = p' @ R. Writes the chunks back and resets
        ``self._rotation`` to identity.

        Args:
            use_gpu (bool, optional): If True and CuPy is available, perform the
                rotation on GPU before saving to CPU. Defaults to True.

        Raises:
            ValueError: If ``_rotation`` or ``_chunk_total`` is not initialized.

        Returns:
            None
        """
        # Must have a rotation to undo
        if self._rotation is None:
            raise ValueError("No sample rotation matrix is set. Please initialize or load it first.")

        # rotate_sample_relative applies p @ R.T, so p @ R undoes it
        R_undo = np.asarray(self._rotation, dtype=np.float32)

        if self._chunk_total is None:
            raise ValueError("Chunk total is not initialized. Please generate or import sample data first.")

        for i in range(self.chunk_total):
            positions_chunk = self.load_chunk_positions(i + 1, use_gpu=use_gpu, raw=True)

            if cp is not None and isinstance(positions_chunk, cp.ndarray):
                # GPU path: do matrix multiply on device
                positions_chunk = positions_chunk @ cp.asarray(R_undo)
                positions_chunk_cpu = positions_chunk.get()
                self.write_chunk_positions(positions_chunk_cpu, i + 1)
            else:
                # CPU path
                positions_chunk = positions_chunk @ R_undo
                self.write_chunk_positions(positions_chunk, i + 1)
        
        # Reset rotation to identity
        self._rotation = np.eye(3, dtype=np.float32)
        print("All atomic positions de-rotated. Sample rotation is now the identity matrix.")
        
    def zero_sample(self, use_gpu=True):
        """
        Center and de-rotate the sample in-place.

        Calls ``zero_sample_position`` followed by ``zero_sample_rotation``.

        Args:
            use_gpu (bool, optional): If True and CuPy is available, enable GPU
                acceleration for both steps. Defaults to True.

        Returns:
            None
        """
        # First center positions at the origin, then remove any global rotation
        self.zero_sample_position(use_gpu=use_gpu)
        self.zero_sample_rotation(use_gpu=use_gpu)
        
    def rotate_sample_relative(self, axis, dangle, degrees=True, use_gpu=True):
        """
        Apply an additional rotation to all atoms and update state.

        Computes an active rotation matrix R for the given axis and angle,
        applies it to every chunk as p @ R.T (the same convention as
        ``Crystal.rotate_crystal``, so (1, 0, 0) rotated +90 degrees about z
        becomes (0, 1, 0)), writes the results, and left-multiplies the stored
        ``_rotation`` by R. ``zero_sample_rotation`` undoes the accumulated
        rotation exactly.

        Args:
            axis (array-like): 3-vector for the rotation axis.
            dangle (float): Angle of rotation. Interpreted as degrees if
                ``degrees=True``, otherwise radians.
            degrees (bool, optional): If True, convert ``dangle`` from degrees
                to radians. Defaults to True.
            use_gpu (bool, optional): If True and CuPy is available, perform the
                rotation on GPU before saving to CPU. Defaults to True.

        Raises:
            ValueError: If ``_chunk_total`` is not initialized.

        Returns:
            None
        """
        # Convert to radians if specified in degrees
        if degrees:
            dangle = np.deg2rad(dangle)
        
        # Build the rotation matrix and ensure float32 for consistency
        R = self.get_rotation(axis, dangle).astype(np.float32)
        # Positions are row vectors, so the active rotation is p @ R.T
        R_T = np.ascontiguousarray(R.T)

        if self._chunk_total is None:
            raise ValueError("Chunk total is not initialized. Please generate or import sample data first.")

        for i in range(self.chunk_total):
            positions_chunk = self.load_chunk_positions(i + 1, use_gpu=use_gpu, raw=True)
            if cp is not None and isinstance(positions_chunk, cp.ndarray):
                # GPU path
                positions_chunk = positions_chunk @ cp.asarray(R_T)
                positions_chunk_cpu = positions_chunk.get()
                self.write_chunk_positions(positions_chunk_cpu, i + 1)
            else:
                # CPU path
                positions_chunk = positions_chunk @ R_T
                self.write_chunk_positions(positions_chunk, i + 1)
        
        # Update the stored global rotation
        self._rotation = R @ self._rotation
        print(f"Sample rotated by {dangle:.4f} radians about axis {axis}. "
              f"Updated sample rotation matrix:\n{self._rotation}")

    def translate_sample_relative(self, offset_vector, use_gpu=True):  # update this to use dx, dy, dz
        """
        Translate the sample by adding an offset to all atom positions.

        Reloads each chunk, adds ``offset_vector`` to every position, writes the
        results, and updates ``self._offset`` accordingly.

        Args:
            offset_vector (array-like): Length-3 translation vector in position units.
            use_gpu (bool, optional): If True and CuPy is available, perform the
                addition on GPU before saving to CPU. Defaults to True.

        Raises:
            ValueError: If ``_chunk_total`` is not initialized.

        Returns:
            None
        """
        if self._chunk_total is None:
            raise ValueError("Chunk total is not initialized. Please generate or import sample data first.")
        
        # Normalize input to float32 ndarray for consistent math
        offset_np = np.array(offset_vector, dtype=np.float32)
        
        for i in range(self.chunk_total):
            positions_chunk = self.load_chunk_positions(i + 1, use_gpu=use_gpu, raw=True)
            if cp is not None and isinstance(positions_chunk, cp.ndarray):
                # GPU path
                positions_chunk += cp.asarray(offset_np)
                positions_chunk_cpu = positions_chunk.get()
                self.write_chunk_positions(positions_chunk_cpu, i + 1)
            else:
                # CPU path
                positions_chunk += offset_np
                self.write_chunk_positions(positions_chunk, i + 1)
        
        # Update the stored offset
        if self._offset is None:
            self._offset = offset_np
        else:
            self._offset += offset_np
        
        print(f"Sample translated by {offset_vector}. New offset is {self._offset}.")
    # -------------------------------------
    
    # -------------------------------------
    # Sample generation
    def _gpu_stream_chunk(self, material, chunk_position, chunk_dimensions, stream):
        """
        Generate, filter, and offset a chunk on a given CUDA stream.

        Builds atomic positions for a single geometric chunk entirely on GPU:
        1) Computes lattice positions in the sample frame.
        2) Broadcasts unit-cell atom offsets and flattens to sites.
        3) Applies the half-open in-box mask on [0, dimensions).
        4) Shifts to centered coordinates using offset - 0.5 * dimensions.

        Args:
            material: Object holding lattice info with attributes
                ``lattice_matrix`` (3x3), ``lattice_atom_cartesian`` (A, 3).
            chunk_position (array-like): Length-3 chunk origin in sample frame.
            chunk_dimensions (array-like): Length-3 integer extents in unit cells.
            stream (cupy.cuda.Stream): CUDA stream to enqueue the work on.

        Returns:
            tuple[cp.ndarray, cp.ndarray]:
                - pos_sel_cp: (M, 3) float32 positions in centered sample frame.
                - idx_sel_cp: (M,) int64 indices into the flattened lattice sites.

        Raises:
            RuntimeError: If CuPy is not available.

        Notes:
            This function only enqueues work on the provided stream and does not
            synchronize. The caller decides when to synchronize.
        """
        if cp is None:
            raise RuntimeError("CuPy is not available but _gpu_stream_chunk was called")

        with stream:
            # Crystal -> sample transforms
            lattice_matrix_cp = cp.asarray(material.lattice_matrix, dtype=cp.float32)
            chunk_position_cp = cp.asarray(chunk_position, dtype=cp.float32)

            # Lattice points of this chunk in sample frame
            lattice_positions_C = self.get_flat_grid(chunk_dimensions, use_gpu=True)
            lattice_positions_S = lattice_positions_C @ lattice_matrix_cp + chunk_position_cp

            # Unit-cell atom offsets, broadcast over lattice points, then flatten
            atom_uc = cp.asarray(material.lattice_atom_cartesian, dtype=cp.float32)
            atomic_positions = (lattice_positions_S[:, cp.newaxis, :] +
                                atom_uc[cp.newaxis, :, :]).reshape(-1, 3)

            # Half-open in-box mask on [0, dimensions)
            dims = cp.asarray(self.dimensions, dtype=cp.float32)
            mask = self._in_box_mask(atomic_positions, dims, cp)

            # Compact on GPU
            pos_sel_cp = atomic_positions[mask, :]

            # Offset shift (centered sample)
            offset_cp = cp.asarray(self.offset, dtype=cp.float32)
            pos_sel_cp = pos_sel_cp + (offset_cp - 0.5 * dims)

            # Selected flattened indices (used to map species on CPU via modulo)
            idx_sel_cp = cp.where(mask)[0].astype(cp.int64, copy=False)

        return pos_sel_cp, idx_sel_cp
    
    def get_chunk_positions(self, material):
        """
        Compute candidate chunk origins and dimensions that intersect the sample.

        Workflow:
          1) Transform the sample corners into the lattice frame and estimate the
             number of lattice units spanned by the sample.
          2) Choose a base uniform chunk size from chunk_volume and lattice_volume,
             then adjust so chunks tile the spanned region.
          3) Build candidate chunk origins, convert to the sample frame, and form
             their 8-corner boxes.
          4) AABB prefilter against [0, dimensions], then run SAT via CFFI on the
             survivors to keep only true intersections.

        Args:
            material: An object with fields:
                - lattice_matrix: 3x3 matrix with row vectors a, b, c.
                - lattice_volume: Scalar volume of one lattice unit cell.

        Returns:
            tuple[np.ndarray, np.ndarray]:
                - chunk_positions (float32, shape (M, 3)): Origins of accepted
                  chunks in the sample frame.
                - chunk_dimensions (float32, shape (3,)): Integer-like chunk
                  sizes in lattice units for each axis.

        Notes:
            Uses an AABB prefilter for speed and then a robust SAT test through
            :meth:`parallelepipeds_intersect_cffi`.
        """
        lattice_matrix = material.lattice_matrix
        lattice_volume = material.lattice_volume

        inv_lattice_matrix = np.linalg.inv(lattice_matrix)

        # Corners of sample in lattice frame for span measurement
        corners_in_lattice = self.corners @ inv_lattice_matrix

        # Number of lattice units spanning the sample
        lattice_units = np.ceil(
            np.max(corners_in_lattice, axis=0) - np.min(corners_in_lattice, axis=0)
        )

        # Default chunk size in unit cells for each axis
        base_cells = np.floor((self.chunk_volume / lattice_volume) ** (1.0 / 3.0))
        chunk_dimensions = np.zeros(lattice_units.shape, dtype=np.float32) + base_cells

        # Ensure chunk_dimensions are not smaller than the sample span along axes
        size_check = lattice_units > chunk_dimensions
        if not np.all(size_check):
            # Keep dims that are not smaller than sample size, adjust others
            tmp = np.min((chunk_dimensions, lattice_units), axis=0)
            chunk_dimensions[~size_check] = tmp[~size_check]
            # Rebalance remaining dims
            remaining = np.sum(size_check)
            if remaining > 0:
                scale = ((self.chunk_volume / lattice_volume) /
                        np.prod(chunk_dimensions[~size_check])) ** (1.0 / remaining)
                chunk_dimensions[size_check] = np.floor(scale)
                # Ensure aligned division of lattice_units by chunk_dimensions
                chunk_dimensions[size_check] = np.floor(
                    lattice_units[size_check] /
                    np.ceil(lattice_units[size_check] / chunk_dimensions[size_check])
                )

        # How many chunks along each axis
        chunk_units = np.ceil(lattice_units / chunk_dimensions).astype(np.int64)
        N_x = int(chunk_units[0])
        N_y = int(chunk_units[1])
        N_z = int(chunk_units[2])

        # Convert to sample frame and center relative to sample [0..dimensions]
        adj_val = (lattice_units * 0.5) - (self.dimensions @ inv_lattice_matrix * 0.5)

        # Precompute corner offsets once: 8x3 offsets in sample frame for one chunk
        u8 = self.get_unit_corners().astype(np.float32)
        corner_offsets_S = (
            u8 * chunk_dimensions.astype(np.float32)
        ) @ lattice_matrix.astype(np.float32)

        # AABB bounds for the sample box
        sample_min = np.zeros(3, dtype=np.float32)
        sample_max = self.dimensions.astype(np.float32)

        # Reference 8 corners of the sample in sample frame (for SAT)
        sample_corners_S = (self.get_unit_corners() @ self.matrix)

        # Batched candidate-chunk enumeration.
        TARGET_BATCH_BYTES = hardware.candidate_batch_bytes()
        # Per-candidate cost.  Live allocations during a batch include:
        #   ii, jj, kk (3 * float32)           = 12 B
        #   grid_C   (3 * float32)             = 12 B
        #   grid_S   (3 * float32)             = 12 B
        #   chunk_corners_S (8 * 3 * float32)  = 96 B
        #   cc_min / cc_max (2 * 3 * float32)  = 24 B
        #   aabb_mask + temporaries            ~  4 B
        #   matmul temporary (grid_C - adj_val + output) ~ 24 B
        #   broadcast temporary for corners_S construction ~ 96 B
        #   SAT pts1 float64 (192 B) on AABB survivors only -- usually tiny
        # Total live peak ~ 280 B/candidate, plus numpy overhead and
        # intermediate matmul buffers brings real peak closer to 800 B.
        BYTES_PER_CANDIDATE = 800

        # Choose the longest axis of the candidate grid as the batched axis
        # (so within-batch arrays stay close to the target bound).
        axis_lens = [N_x, N_y, N_z]
        axis_order = sorted(range(3), key=lambda i: axis_lens[i], reverse=True)
        long_axis = axis_order[0]
        cross_size = max(1, axis_lens[axis_order[1]] * axis_lens[axis_order[2]])
        max_per_batch = max(
            1, TARGET_BATCH_BYTES // (BYTES_PER_CANDIDATE * cross_size)
        )
        batch_along_long = max(1, min(axis_lens[long_axis], int(max_per_batch)))

        survivors = []

        def _build_grid_C_batch(start_long, end_long):
            """Build chunk-origin grid (in lattice/crystal frame) for one
            batch slice along ``long_axis``.  Returns float32 (M, 3)."""
            batch_lens = list(axis_lens)
            batch_lens[long_axis] = end_long - start_long
            d0, d1, d2 = batch_lens
            # The standard (i, j, k) flat-grid pattern, but only over the
            # long-axis sub-range [start_long, end_long).
            ii = np.repeat(
                np.arange(d0, dtype=np.float32) +
                (start_long if long_axis == 0 else 0),
                d1 * d2,
            )
            jj = np.tile(
                np.repeat(
                    np.arange(d1, dtype=np.float32) +
                    (start_long if long_axis == 1 else 0),
                    d2,
                ),
                d0,
            )
            kk = np.tile(
                np.arange(d2, dtype=np.float32) +
                (start_long if long_axis == 2 else 0),
                d0 * d1,
            )
            return np.stack((ii, jj, kk), axis=1) * chunk_dimensions.astype(np.float32)

        for start_long in range(0, axis_lens[long_axis], batch_along_long):
            end_long = min(start_long + batch_along_long,
                           axis_lens[long_axis])

            # Candidate chunk origins for this batch (lattice -> sample frame)
            grid_C_batch = _build_grid_C_batch(start_long, end_long)
            grid_S_batch = (grid_C_batch - adj_val) @ lattice_matrix

            # AABB prefilter for this batch.  corner_offsets_S is identical
            # for every chunk, so the per-chunk AABB is just grid_S + (min/max)
            # of those 8 offsets -- avoid materialising the (M, 8, 3) broadcast
            # and the axis=1 reduction (multi-GB, single-threaded NumPy).
            offsets_min = corner_offsets_S.min(axis=0)   # (3,)
            offsets_max = corner_offsets_S.max(axis=0)   # (3,)
            cc_min = grid_S_batch + offsets_min[np.newaxis, :]
            cc_max = grid_S_batch + offsets_max[np.newaxis, :]
            aabb_mask = (
                (cc_max[:, 0] >= sample_min[0]) & (cc_min[:, 0] <= sample_max[0]) &
                (cc_max[:, 1] >= sample_min[1]) & (cc_min[:, 1] <= sample_max[1]) &
                (cc_max[:, 2] >= sample_min[2]) & (cc_min[:, 2] <= sample_max[2])
            )
            if not np.any(aabb_mask):
                # Free batch arrays and continue
                del grid_C_batch, grid_S_batch, cc_min, cc_max
                continue

            # Build (M, 8, 3) corners only for the AABB survivors -- this is
            # typically a few thousand chunks even when the batch is millions.
            survivor_grid_S = grid_S_batch[aabb_mask, :]
            survivor_corners_S = (
                survivor_grid_S[:, np.newaxis, :] +
                corner_offsets_S[np.newaxis, :, :]
            )

            # SAT test on AABB survivors only
            sat_mask_sub = self.parallelepipeds_intersect_cffi(
                self._intersect_function,
                self._ffi_object,
                survivor_corners_S,
                sample_corners_S,
                eps=1e-12,
            )
            if np.any(sat_mask_sub):
                survivors.append(
                    survivor_grid_S[sat_mask_sub, :].astype(np.float32, copy=False)
                )
            del (grid_C_batch, grid_S_batch, cc_min, cc_max,
                 survivor_grid_S, survivor_corners_S)

        if survivors:
            chunk_positions_S = np.concatenate(survivors, axis=0)
        else:
            chunk_positions_S = np.zeros((0, 3), dtype=np.float32)
        return (chunk_positions_S.astype(np.float32, copy=False),
                chunk_dimensions.astype(np.float32, copy=False))
        
    def parallelepipeds_intersect_cffi(self, compiled_code, ffi_object, pts1, pts2, eps=1e-12):
        """
        Run a batched SAT intersection test via the verified CFFI module.

        Converts input arrays to contiguous float64 buffers, passes them to the
        C function, and returns a boolean mask of intersections.

        Args:
            compiled_code: Module returned by ``compile_parallelepipeds_intersect_batch_cffi``
                exposing ``check_parallelepipeds_intersect_batch``.
            ffi_object: CFFI FFI instance used to create C views of NumPy buffers.
            pts1 (np.ndarray): Array of shape (N, 8, 3) or equivalent with the 8
                corners of N boxes in the same frame as ``pts2``.
            pts2 (np.ndarray): Array of shape (8, 3) with corners of the reference box.
            eps (float, optional): Axis-length threshold used by the C code to
                skip near-degenerate separating axes. Defaults to 1e-12.

        Returns:
            np.ndarray: Boolean array of shape (N,) where True means the
            corresponding parallelepiped intersects ``pts2``.
        """
        # Ensure contiguous float64 buffers for direct C access
        pts1 = np.ascontiguousarray(pts1, dtype=np.float64)
        pts2 = np.ascontiguousarray(pts2, dtype=np.float64)
        n = int(pts1.shape[0])

        # Output buffer for integer flags from C (0 or 1)
        results_int = np.zeros(n, dtype=np.int32)

        # Build CFFI pointers without copying
        c_all = ffi_object.from_buffer("double[]", pts1)
        c_arr2 = ffi_object.from_buffer("double[]", pts2)
        c_out = ffi_object.cast("int *", results_int.ctypes.data)

        # Call the verified C function
        compiled_code.check_parallelepipeds_intersect_batch(
            c_all, c_arr2, float(eps), n, c_out
        )
        # Convert 0/1 flags to boolean mask
        return results_int == 1

    def get_lattice_positions(self, material, chunk_position, chunk_dimensions, use_gpu=True):
        """
        Compute lattice point positions in the sample frame for one chunk.

        Args:
            material: Object with ``lattice_matrix`` (3x3), row vectors a, b, c.
            chunk_position (array-like): Length-3 origin for this chunk in the
                sample frame.
            chunk_dimensions (array-like): Integer-like extents (cells) per axis.
            use_gpu (bool, optional): If True and CuPy is available, returns a
                ``cp.ndarray``; otherwise returns a ``np.ndarray``. Defaults to True.

        Returns:
            np.ndarray or cp.ndarray: Array of shape (d0*d1*d2, 3), dtype float32,
            with lattice points transformed into the sample frame.
        """
        lattice_matrix = material.lattice_matrix

        if use_gpu and (cp is not None):
            # GPU path
            lattice_matrix_cp = cp.asarray(lattice_matrix, dtype=cp.float32)
            chunk_position_cp = cp.asarray(chunk_position, dtype=cp.float32)

            lattice_positions_C = self.get_flat_grid(chunk_dimensions, use_gpu=True)
            lattice_positions_S = lattice_positions_C @ lattice_matrix_cp + chunk_position_cp
            return lattice_positions_S

        else:
            # CPU path (single-precision for consistency)
            lattice_matrix_np = lattice_matrix.astype(np.float32)
            chunk_position_np = np.array(chunk_position, dtype=np.float32)

            lattice_positions_C = self.get_flat_grid(chunk_dimensions, use_gpu=False)
            lattice_positions_S = lattice_positions_C @ lattice_matrix_np + chunk_position_np
            return lattice_positions_S

    def get_atomic_data(
        self,
        material,
        chunk_position,
        chunk_dimensions,
        use_gpu=True,
        stream=None,
        return_on_gpu=False,
        lattice_atom_cartesian_cp=None,
        offset_gpu=None,
        dim_half_gpu=None,
        species_rng=None,
        return_sites=False
    ):
        """
        Build atom positions and species for a single geometric chunk.

        On GPU:
            - Expands lattice points by the unit-cell atom offsets,
              masks to [0, dimensions) (half-open, see `_in_box_mask`), applies
              the centering shift (offset - 0.5*dimensions), and optionally
              returns GPU arrays without host copies.
        On CPU:
            - Performs the equivalent operations using NumPy and returns host arrays.

        Args:
            material: Object with fields:
                - lattice_atom_cartesian: (A, 3) array of unit-cell atom offsets.
                - species: 1-D array-like with A species labels for a unit cell.
            chunk_position (array-like): Length-3 origin in the sample frame.
            chunk_dimensions (array-like): Integer-like extents (cells) per axis.
            use_gpu (bool, optional): Enable CuPy path if available. Defaults to True.
            stream (cupy.cuda.Stream | None, optional): CUDA stream for queuing work.
            return_on_gpu (bool, optional): If True, returns GPU arrays
                (positions_cp, mask_cp, site_count) for deferred host processing.
            lattice_atom_cartesian_cp (cp.ndarray | None, optional): Preloaded
                device array of ``material.lattice_atom_cartesian`` to avoid
                re-uploading per chunk.
            offset_gpu (cp.ndarray | None, optional): Preloaded device copy of
                ``self.offset``.
            dim_half_gpu (cp.ndarray | None, optional): Preloaded device copy of
                ``self.dimensions * 0.5``.
            species_rng (np.random.Generator | None, optional): Generator for
                the alloy species draw of this chunk (streaming mode). None
                uses the shared alloy generator.
            return_sites (bool, optional): Also return the undisplaced
                sites (after the shape cut and the centering, before
                `set_custom_displacement`), on the backend of the positions.

        Returns:
            tuple:
                If ``return_on_gpu`` is False (default):
                    (positions_np, species_np)
                If ``return_on_gpu`` is True:
                    (positions_cp, mask_cp, site_count)
                With ``return_sites`` the sites are appended.

        Notes:
            This method does not synchronize the provided stream; callers should
            synchronize as needed when ``return_on_gpu`` is True.
        """
        use_gpu = (use_gpu and (cp is not None))

        if use_gpu:
            # Use provided stream or default null stream
            s = stream if (stream is not None) else cp.cuda.Stream.null

            with s:
                # Preload invariant device arrays if not provided
                if lattice_atom_cartesian_cp is None:
                    lattice_atom_cartesian_cp = cp.asarray(
                        material.lattice_atom_cartesian, dtype=cp.float32
                    )
                if offset_gpu is None:
                    offset_gpu = cp.asarray(self.offset, dtype=cp.float32)
                if dim_half_gpu is None:
                    dim_half_gpu = cp.asarray(self.dimensions * 0.5, dtype=cp.float32)

                # Lattice positions in this chunk on GPU
                lattice_positions_cp = self.get_lattice_positions(
                    material, chunk_position, chunk_dimensions, use_gpu=True
                )  # uses current stream

                # Expand to atom sites, then flatten
                atomic_positions_S = (
                    lattice_positions_cp[:, cp.newaxis, :] + lattice_atom_cartesian_cp[cp.newaxis, :, :]
                ).reshape(-1, 3)

                # Box and (for ellipsoid samples) ellipsoid mask
                mask = self._shape_mask(atomic_positions_S, cp)

                # Filter and apply center/offset
                atomic_positions_S = atomic_positions_S[mask, :]
                atomic_positions_S += (offset_gpu - dim_half_gpu)
                sites_S = atomic_positions_S
                atomic_positions_S = self._apply_custom_displacement(atomic_positions_S, cp)

                if return_on_gpu:
                    # Defer host copies; caller will handle mask/species tiling
                    site_count = int(lattice_positions_cp.shape[0])
                    if return_sites:
                        return atomic_positions_S, mask, site_count, sites_S
                    return atomic_positions_S, mask, site_count

                # Host path: bring back positions and mask, then map species on CPU
                mask_np = mask.get()
                positions_np = atomic_positions_S.get()

                atomic_species = self._build_species(
                    material.species, int(lattice_positions_cp.shape[0]), mask_np, rng=species_rng
                )
                if return_sites:
                    return (positions_np.astype(np.float32, copy=False), atomic_species,
                            sites_S.get().astype(np.float32, copy=False))
                return positions_np.astype(np.float32, copy=False), atomic_species

        # CPU branch (unchanged semantics)
        lattice_atom_cartesian_np = material.lattice_atom_cartesian.astype(np.float32)
        lattice_positions_np = self.get_lattice_positions(
            material, chunk_position, chunk_dimensions, use_gpu=False
        )

        atomic_positions_S = (
            lattice_positions_np[:, np.newaxis, :].astype(np.float32) +
            lattice_atom_cartesian_np[np.newaxis, :, :]
        ).reshape(-1, 3)

        # Box and (for ellipsoid samples) ellipsoid mask
        mask = self._shape_mask(atomic_positions_S, np)

        # Apply mask and center/offset shift
        atomic_positions_S = atomic_positions_S[mask, :].astype(np.float32)
        atomic_species = self._build_species(
            material.species, lattice_positions_np.shape[0], mask, rng=species_rng
        )

        offset_np = self.offset.astype(np.float32)
        dim_half_np = (self.dimensions * 0.5).astype(np.float32)
        atomic_positions_S += (offset_np - dim_half_np)
        sites_S = atomic_positions_S
        atomic_positions_S = self._apply_custom_displacement(atomic_positions_S, np)
        if return_sites:
            return atomic_positions_S, atomic_species, sites_S
        return atomic_positions_S, atomic_species

    def generate_sample_single(
        self,
        material,
        flush_size=100000000,
        use_gpu=True,
        gpu_streams=None,
        writer_threads=3,
        n_gpus=None,
        alloy_species=None,
        alloy_concentrations=None,
        alloy_seed=None,
        streaming_exact=True
    ):
        """
        Generate and persist the sample to disk in fixed-size chunks.

        The function:
          - Computes geometric chunks once using :meth:`get_chunk_positions`.
          - Streams generated atoms into CPU buffers of length ``flush_size``.
          - Writes chunked ``.npy`` files for positions and species via a
            thread pool to overlap I/O.
          - Runs a multi-stream GPU path if available; otherwise, or upon GPU
            failure, it falls back to a pure-CPU path without losing progress.
          - Supports multi-GPU acceleration when n_gpus > 1.

        Args:
            material: Object with lattice and unit-cell definitions used by
                :meth:`get_atomic_data`.
            flush_size (int, optional): Number of atoms per on-disk chunk.
                Defaults to 100_000_000.
            use_gpu (bool, optional): Enable the GPU generation path if CuPy and
                a CUDA device are available. Defaults to True.
            gpu_streams (int, optional): Number of concurrent CUDA streams to
                pipeline GPU work per GPU. Defaults to 4.
            writer_threads (int, optional): Number of I/O worker threads for
                writing chunks to disk. Defaults to 3.
            n_gpus (int, optional): Number of GPUs to use. Default (None) uses
                all available GPUs. Set to 1 to force single-GPU mode.
            alloy_species (list[str] | None, optional): Element symbols for
                random alloy assignment (e.g. ``["Fe", "Co"]``). Each atom site
                is randomly assigned one of these species instead of the CIF
                species. None (default) uses the CIF species.
            alloy_concentrations (list[float] | None, optional): Per-species
                probabilities (must sum to 1.0). Must match the length of
                ``alloy_species``. None defaults to equal probabilities.
            alloy_seed (int | None, optional): Seed for the random number
                generator used for alloy species assignment. None (default)
                gives non-deterministic results.

        Returns:
            None

        Notes:
            On success, updates ``self._chunk_total`` with the number of files
            written. Progress already written is preserved if the GPU path
            encounters an error and falls back to CPU.
        """
        # Set up alloy mode if requested
        self._setup_alloy(alloy_species, alloy_concentrations, alloy_seed)

        # Build geometric chunks once
        self._chunk_positions, self._chunk_dimensions = self.get_chunk_positions(material)
        num_geom = int(self.chunk_positions.shape[0])

        # Early out if there is nothing to do
        if num_geom == 0:
            self._chunk_total = 0
            return

        if self._streaming_mode:
            self._streaming_use_gpu = use_gpu  # Remember GPU preference for streaming
            self._streaming_material = material
            # streaming_exact=False: no count pass; chunks are runs of whole
            # geometric chunks (see _compute_streaming_chunk_mapping)
            self._compute_streaming_chunk_mapping(material, flush_size, exact=bool(streaming_exact))
            # Streaming draws alloy species per chunk from the root seed
            self._teardown_alloy()
            return

        flush_size = int(flush_size)

        # Bounded writer pool for chunk files
        def _write_chunk(idx, pos_arr, spc_arr):
            self.write_chunk_positions(pos_arr, idx)
            self.write_chunk_species(spc_arr, idx)
            return idx

        writer = _ChunkWriter(_write_chunk, writer_threads)

        # CPU-side streaming buffers shared by both GPU and CPU paths
        buf_pos = None
        buf_spc = None
        fill = 0
        file_chunk_index = 0

        def _accumulate_to_buffers(pos_np, spc_np):
            nonlocal buf_pos, buf_spc, fill, file_chunk_index
            n = int(pos_np.shape[0])
            if n == 0:
                return
            spc_np = np.asarray(self._apply_custom_species(pos_np, spc_np, np))
            if buf_pos is None:
                buf_pos = np.empty((flush_size, 3), dtype=pos_np.dtype)
                buf_spc = np.empty((flush_size,), dtype=spc_np.dtype)
            elif not np.can_cast(spc_np.dtype, buf_spc.dtype, casting="safe"):
                # A longer label than the buffer holds (e.g. a custom species
                # 'Si' on a 'C' host) or a wider code: widen the buffer rather
                # than truncate the labels written to disk.
                buf_spc = buf_spc.astype(np.promote_types(buf_spc.dtype, spc_np.dtype))

            start = 0
            while start < n:
                space = flush_size - fill
                take = (n - start) if (n - start) < space else space

                buf_pos[fill:fill + take] = pos_np[start:start + take]
                buf_spc[fill:fill + take] = spc_np[start:start + take]

                fill += take
                start += take

                if fill == flush_size:
                    file_chunk_index += 1
                    # Copy slices to isolate from subsequent overwrites
                    writer.submit(file_chunk_index, buf_pos.copy(), buf_spc.copy())
                    fill = 0  # reset

        def _flush_tail():
            nonlocal fill, file_chunk_index
            if fill > 0:
                file_chunk_index += 1
                writer.submit(file_chunk_index, buf_pos[:fill].copy(), buf_spc[:fill].copy())
                fill = 0

        # Geometric chunks already drained into the buffers; a GPU failure
        # resumes with exactly the ones still missing
        done = set()

        try:
            # Decide if we can and should use GPU, and how many
            gpu_ok = False
            available_gpus = 0
            if use_gpu and (cp is not None):
                try:
                    devices = hardware.gpu_devices()
                    available_gpus = len(devices)
                    gpu_ok = (available_gpus > 0)
                except Exception:
                    gpu_ok = False

            # Determine number of GPUs to use
            if n_gpus is None:
                use_n_gpus = max(1, available_gpus)
            else:
                use_n_gpus = min(int(n_gpus), available_gpus) if available_gpus > 0 else 0

            # Multi-GPU path: chunks are sharded round-robin over the GPUs and
            # handed back to this thread in geometric order, so the file chunks
            # do not depend on which GPU finished first
            if gpu_ok and use_n_gpus > 1:
                try:
                    n_streams = hardware.gen_streams_per_gpu(self.geometric_chunk_atoms(material), gpu_streams)

                    shards = hardware.split_round_robin(num_geom, devices[:use_n_gpus])

                    gpu_errors = [None] * use_n_gpus
                    results = _OrderedResults(window=hardware.host_chunk_slots(
                        hardware.bytes_per("gen_host_per_atom"), self.geometric_chunk_atoms(material),
                        use_n_gpus * (n_streams + 1), floor=use_n_gpus))

                    def gpu_worker(dev_id, my_chunks):
                        """Generate this GPU's chunks and hand them over in order."""
                        produced = 0
                        try:
                            cp.cuda.Device(devices[dev_id]).use()

                            # Per-GPU stream ring
                            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(n_streams)]

                            # Preload GPU invariants once per device
                            lattice_cp = cp.asarray(material.lattice_atom_cartesian, dtype=cp.float32)
                            offset_cp = cp.asarray(self.offset, dtype=cp.float32)
                            dim_half_cp = cp.asarray(self.dimensions * 0.5, dtype=cp.float32)

                            inflight = []
                            enq_idx = 0

                            def _enqueue_local(chunk_i, s):
                                with s:
                                    pos_cp, mask_cp, site_count = self.get_atomic_data(
                                        material,
                                        self.chunk_positions[chunk_i, :],
                                        self._chunk_dimensions,
                                        use_gpu=True,
                                        stream=s,
                                        return_on_gpu=True,
                                        lattice_atom_cartesian_cp=lattice_cp,
                                        offset_gpu=offset_cp,
                                        dim_half_gpu=dim_half_cp
                                    )
                                ev = cp.cuda.Event()
                                ev.record(s)
                                inflight.append({
                                    "index": chunk_i,
                                    "event": ev,
                                    "pos_cp": pos_cp,
                                    "mask_cp": mask_cp,
                                    "site_count": site_count
                                })

                            def _drain_local():
                                nonlocal produced
                                task = inflight.pop(0)
                                task["event"].synchronize()
                                pos_np = task["pos_cp"].get()
                                mask_np = task["mask_cp"].get()
                                results.put(task["index"], (pos_np, mask_np, task["site_count"]))
                                produced += 1
                                del task

                            # Fill-drain loop for this GPU's chunks
                            ring = n_streams
                            while ((enq_idx < len(my_chunks)) or inflight) and not results.stopped:
                                while (enq_idx < len(my_chunks)) and (len(inflight) < ring):
                                    s = streams[enq_idx % ring]
                                    try:
                                        _enqueue_local(my_chunks[enq_idx], s)
                                    except cp.cuda.memory.OutOfMemoryError as exc:
                                        # Device full: let the ring drain, then
                                        # carry on with one chunk less in flight.
                                        if not inflight:
                                            raise RuntimeError(
                                                f"chunk {my_chunks[enq_idx] + 1} does not fit on GPU {dev_id} "
                                                f"even on its own; create the sample with a smaller "
                                                f"chunk_volume") from exc
                                        while inflight:
                                            _drain_local()
                                        cp.get_default_memory_pool().free_all_blocks()
                                        ring = max(1, ring - 1)
                                        self._log("normal", f"[sample] GPU {dev_id} out of memory; "
                                                            f"continuing with {ring} chunk(s) in flight")
                                        continue
                                    enq_idx += 1

                                if inflight:
                                    _drain_local()

                            try:
                                cp.get_default_memory_pool().free_all_blocks()
                            except Exception:
                                pass

                        except Exception as e:
                            gpu_errors[dev_id] = e
                            self._log("normal", f"[sample] GPU {dev_id} failed after {produced} of "
                                                f"{len(my_chunks)} chunks: {type(e).__name__}: {e}")
                            results.fail(my_chunks[produced:])

                    threads = []
                    for dev_id in range(use_n_gpus):
                        if shards[dev_id]:
                            t = threading.Thread(
                                target=gpu_worker,
                                args=(dev_id, shards[dev_id]),
                                name=f"GPU-{dev_id}"
                            )
                            t.start()
                            threads.append(t)

                    # Consume in geometric order; species are built here so the
                    # alloy draw order is fixed as well
                    for i in range(num_geom):
                        item = results.take(i)
                        if item is None:
                            break
                        pos_np, mask_np, site_count = item
                        spc_np = self._build_species(material.species, site_count, mask_np)
                        _accumulate_to_buffers(pos_np, spc_np)
                        done.add(i)
                        del pos_np, mask_np, spc_np, item

                    results.stop()
                    for t in threads:
                        t.join()

                    if any(e is not None for e in gpu_errors):
                        gpu_ok = False

                except Exception as e:
                    self._log("normal", f"[sample] multi-GPU generation failed, continuing on CPU: "
                                        f"{type(e).__name__}: {e}")
                    try:
                        for dev_id in range(use_n_gpus):
                            cp.cuda.Device(devices[dev_id]).use()
                            cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass
                    gpu_ok = False

            # Single-GPU path
            elif gpu_ok:
                try:
                    cp.cuda.Device(devices[0]).use()
                    n_streams = hardware.gen_streams_per_gpu(self.geometric_chunk_atoms(material), gpu_streams)
                    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(n_streams)]

                    # Preload invariants once
                    lattice_atom_cartesian_cp = cp.asarray(material.lattice_atom_cartesian, dtype=cp.float32)
                    offset_gpu = cp.asarray(self.offset, dtype=cp.float32)
                    dim_half_gpu = cp.asarray(self.dimensions * 0.5, dtype=cp.float32)

                    inflight = []  # list of dicts: {index, event, pos_cp, mask_cp, site_count}
                    enqueue_idx = 0  # next geom-chunk index to enqueue

                    def _enqueue(i, s):
                        with s:
                            pos_cp, mask_cp, site_count = self.get_atomic_data(
                                material,
                                self.chunk_positions[i, :],
                                self._chunk_dimensions,
                                use_gpu=True,
                                stream=s,
                                return_on_gpu=True,
                                lattice_atom_cartesian_cp=lattice_atom_cartesian_cp,
                                offset_gpu=offset_gpu,
                                dim_half_gpu=dim_half_gpu
                            )
                        ev = cp.cuda.Event()
                        ev.record(s)
                        inflight.append({
                            "index": i,
                            "event": ev,
                            "pos_cp": pos_cp,
                            "mask_cp": mask_cp,
                            "site_count": site_count
                        })

                    def _drain_one():
                        task = inflight.pop(0)
                        task["event"].synchronize()

                        # Bring results to host
                        pos_np = task["pos_cp"].get()
                        mask_np = task["mask_cp"].get()

                        # Build species vector on host
                        spc_np = self._build_species(material.species, task["site_count"], mask_np)

                        _accumulate_to_buffers(pos_np, spc_np)
                        done.add(task["index"])

                        # Cleanup local references
                        del pos_np, mask_np, spc_np, task

                    # Fill-drain loop
                    ring = n_streams
                    while (enqueue_idx < num_geom) or inflight:
                        # Enqueue up to ring capacity
                        while (enqueue_idx < num_geom) and (len(inflight) < ring):
                            s = streams[enqueue_idx % ring]
                            try:
                                _enqueue(enqueue_idx, s)
                            except cp.cuda.memory.OutOfMemoryError as exc:
                                # Device full: let the ring drain, then carry
                                # on with one chunk less in flight.
                                if not inflight:
                                    raise RuntimeError(
                                        f"chunk {enqueue_idx + 1} does not fit on the GPU even on its "
                                        f"own; create the sample with a smaller chunk_volume") from exc
                                while inflight:
                                    _drain_one()
                                cp.get_default_memory_pool().free_all_blocks()
                                ring = max(1, ring - 1)
                                self._log("normal", f"[sample] GPU out of memory; continuing with "
                                                    f"{ring} chunk(s) in flight")
                                continue
                            enqueue_idx += 1

                        # Drain at least one task if any are inflight
                        if inflight:
                            _drain_one()

                    # Free GPU memory pool
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass

                except Exception as e:
                    # GPU failure -> fall back to CPU for the chunks not yet drained
                    self._log("normal", f"[sample] GPU generation failed after {len(done)} of "
                                        f"{num_geom} chunks, continuing on CPU: {type(e).__name__}: {e}")
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass
                    gpu_ok = False

            # CPU path (or GPU fallback remainder): only the chunks not yet drained
            if not gpu_ok:
                for i in sorted(set(range(num_geom)) - done):
                    pos_np, spc_np = self.get_atomic_data(
                        material,
                        self.chunk_positions[i, :],
                        self._chunk_dimensions,
                        use_gpu=False
                    )
                    _accumulate_to_buffers(pos_np, spc_np)
                    done.add(i)
                    del pos_np, spc_np

            # Flush trailing partial buffer; every write must succeed before
            # the chunk count is recorded
            _flush_tail()
            writer.finish()
        finally:
            writer.close()

        # Update metadata
        self._chunk_total = int(file_chunk_index)
        # Persist the chunk count with the rest of the metadata so a reloaded
        # sample knows how many chunk files it has.
        self.write_sample_metadata()
        self._teardown_alloy()
        return
    def input_voronoi_seed(self, seeds):
        """
        Set user-provided Voronoi seed map.

        Args:
            seeds (array-like): shape (G, 3) array of seed positions in the same
                coordinate frame as saved atomic positions (i.e., with the sample
                centered at `offset - 0.5*dimensions`).

        Returns:
            np.ndarray: stored seeds (G, 3), float32
        """
        seeds = np.asarray(seeds, dtype=np.float32).reshape(-1, 3)
        if seeds.shape[0] == 0:
            raise ValueError("input_voronoi_seed: empty seed array")
        self._grain_seeds = seeds
        self._grain_count = int(seeds.shape[0])
        return self._grain_seeds

    def input_grain_orientation(self, orientation_matrices):
        """
        Set user-provided grain orientation map.

        Args:
            orientation_matrices (array-like): shape (G, 3, 3). Each 3x3 is an
                active crystal-to-sample rotation applied to the lattice of that
                grain, while its Voronoi cell stays fixed in the sample frame.

        Returns:
            np.ndarray: stored orientation matrices (G, 3, 3), float32
        """
        R = np.asarray(orientation_matrices, dtype=np.float32)
        if R.ndim != 3 or R.shape[1:] != (3, 3):
            raise ValueError("input_grain_orientation expects array of shape (G, 3, 3)")
        if (self._grain_count is not None) and (int(R.shape[0]) != int(self._grain_count)):
            raise ValueError("orientation count does not match number of seeds")
        self._grain_orientations = R
        self._grain_count = int(R.shape[0])
        return self._grain_orientations

    def generate_voronoi_seeds(self, n_grains, method="uniform", random_seed=None):
        """
        Generate Voronoi seeds inside the sample box.

        Two methods:
        - 'uniform': build a near-cubic grid, place one seed per cell center,
                    then jitter each within its cell without crossing borders.
        - 'random' : sample uniform i.i.d. seed positions in the box.

        Args:
            n_grains (int): number of grains (seeds).
            method (str): 'uniform' (default) or 'random'.
            random_seed (int | np.random.SeedSequence | None): RNG seed for
                reproducibility.

        Returns:
            np.ndarray: seeds (G, 3) in world coordinates, dtype float32.
        """
        if n_grains is None or int(n_grains) <= 0:
            raise ValueError("generate_voronoi_seeds: n_grains must be positive")

        rng = self._legacy_rng(random_seed)

        dims = np.asarray(self.dimensions, dtype=np.float32)
        box_min = (self.offset - 0.5 * dims).astype(np.float32)
        box_max = box_min + dims

        if method not in ("uniform", "random"):
            method = "uniform"

        if method == "uniform":
            # Choose integer grid dims close to cube root
            g = int(np.round(n_grains ** (1.0 / 3.0)))
            if g < 1: g = 1
            # Expand to reach or exceed n_grains
            nx = g
            ny = g
            nz = int(np.ceil(float(n_grains) / float(nx * ny)))
            while nx * ny * nz < n_grains:
                # Grow the smallest dimension
                if nx <= ny and nx <= nz:
                    nx += 1
                elif ny <= nx and ny <= nz:
                    ny += 1
                else:
                    nz += 1

            hx, hy, hz = dims[0] / nx, dims[1] / ny, dims[2] / nz
            # cell centers
            cx = box_min[0] + (np.arange(nx, dtype=np.float32) + 0.5) * hx
            cy = box_min[1] + (np.arange(ny, dtype=np.float32) + 0.5) * hy
            cz = box_min[2] + (np.arange(nz, dtype=np.float32) + 0.5) * hz
            X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
            seeds = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(np.float32)

            # jitter within each cell but keep uniqueness per cell
            jitter_scale = np.array([0.45 * hx, 0.45 * hy, 0.45 * hz], dtype=np.float32)
            jitter = (rng.rand(seeds.shape[0], 3).astype(np.float32) * 2.0 - 1.0) * jitter_scale
            seeds = seeds + jitter

            # Trim to exact count if grid overshoots
            if seeds.shape[0] > n_grains:
                sel = rng.choice(seeds.shape[0], size=int(n_grains), replace=False)
                seeds = seeds[sel, :]

        else:
            # Pure random uniform sampling
            seeds = rng.uniform(low=box_min, high=box_max, size=(int(n_grains), 3)).astype(np.float32)

        self._grain_seeds = seeds
        self._grain_count = int(seeds.shape[0])
        return self._grain_seeds

    @staticmethod
    def _legacy_rng(seed):
        """
        RandomState from an int, a SeedSequence, or None (fresh entropy).

        Args:
            seed (int | np.random.SeedSequence | None): Seed source.

        Returns:
            np.random.RandomState
        """
        if isinstance(seed, np.random.SeedSequence):
            return np.random.RandomState(np.random.MT19937(seed))
        return np.random.RandomState(None if seed is None else int(seed))

    @staticmethod
    def _random_rotation_matrix(rng):
        """
        Return a Shoemake-style random rotation matrix (uniform on SO(3)).
        """
        u1, u2, u3 = rng.rand(3)
        q1 = np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2)
        q2 = np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2)
        q3 = np.sqrt(u1)       * np.sin(2.0 * np.pi * u3)
        q4 = np.sqrt(u1)       * np.cos(2.0 * np.pi * u3)
        # quaternion to rotation
        x, y, z, w = q1, q2, q3, q4
        R = np.array([
            [1 - 2*(y*y + z*z),     2*(x*y - z*w),       2*(x*z + y*w)],
            [2*(x*y + z*w),         1 - 2*(x*x + z*z),   2*(y*z - x*w)],
            [2*(x*z - y*w),         2*(y*z + x*w),       1 - 2*(x*x + y*y)]
        ], dtype=np.float32)
        return R

    @staticmethod
    def _align_rotation_from_to(a, b):
        """
        Return a rotation aligning vector a to b (both 3, any length).
        """
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        a = a / (np.linalg.norm(a) + 1e-20)
        b = b / (np.linalg.norm(b) + 1e-20)
        v = np.cross(a, b)
        c = np.dot(a, b)
        if c > 1.0: c = 1.0
        if c < -1.0: c = -1.0
        s = np.linalg.norm(v)
        if s < 1e-12:
            # vectors are parallel (or antiparallel)
            if c > 0:
                return np.eye(3, dtype=np.float32)
            # 180 deg: pick any orthogonal axis
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(a[0]) > 0.9:
                axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            axis = axis - a * np.dot(axis, a)
            axis = axis / (np.linalg.norm(axis) + 1e-20)
            return sample.get_rotation(axis, np.pi).astype(np.float32)
        kmat = np.array([[    0, -v[2],  v[1]],
                        [ v[2],     0, -v[0]],
                        [-v[1],  v[0],     0]], dtype=np.float64)
        R = np.eye(3) + kmat + (kmat @ kmat) * ((1.0 - c) / (s * s + 1e-20))
        return R.astype(np.float32)

    def _orientation_matrices_from_mode(self, n_grains, mode="random",
                                        texture_axis=(0.0, 0.0, 1.0),
                                        spread_deg=5.0,
                                        random_seed=None,
                                        march_r=1.0):
        """
        Build per-grain orientation matrices.

        Modes: 'random' (uniform SO(3)), 'textured' (half-Gaussian tilt about
        texture_axis), 'march-dollase' (tilt drawn from the March-Dollase
        distribution with parameter march_r; r=1 reduces to isotropic).
        `random_seed` may be an int, a SeedSequence, or None.
        """
        rng = self._legacy_rng(random_seed)
        R = np.zeros((int(n_grains), 3, 3), dtype=np.float32)
        if mode not in ("random", "textured", "march-dollase"):
            raise ValueError(
                "unknown orientation mode '%s'; valid modes are "
                "'random', 'textured', 'march-dollase'" % (mode,)
            )

        if mode == "random":
            for g in range(int(n_grains)):
                R[g] = self._random_rotation_matrix(rng)
            return R

        # textured / march-dollase: align lattice z to texture_axis, then apply tilt and random twist
        t = np.asarray(texture_axis, dtype=np.float64)
        if np.linalg.norm(t) < 1e-12:
            t = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        t = t / np.linalg.norm(t)
        R0 = self._align_rotation_from_to(np.array([0.0, 0.0, 1.0], dtype=np.float64), t).astype(np.float32)

        # build two orthonormal vectors spanning plane perp to t
        tmp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(np.dot(tmp, t)) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e1 = tmp - t * np.dot(tmp, t)
        e1 = e1 / (np.linalg.norm(e1) + 1e-20)
        e2 = np.cross(t, e1)

        spread_rad = float(spread_deg) * np.pi / 180.0

        # march-dollase: precompute inverse-CDF grid for the tilt angle
        # P(alpha) ~ sin(alpha) * (r^2 cos^2(alpha) + sin^2(alpha)/r)^(-3/2), alpha in [0, pi/2]
        md_alpha = None
        md_cdf = None
        if mode == "march-dollase":
            r_md = float(march_r)
            if r_md <= 0.0:
                raise ValueError("march_r must be positive")
            md_alpha = np.linspace(0.0, 0.5 * np.pi, 4096)
            pdf = np.sin(md_alpha) * (r_md**2 * np.cos(md_alpha)**2 +
                                      np.sin(md_alpha)**2 / r_md) ** (-1.5)
            md_cdf = np.concatenate(([0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(md_alpha))))
            md_cdf = md_cdf / md_cdf[-1]

        for g in range(int(n_grains)):
            # random twist about t
            twist = rng.uniform(0.0, 2.0*np.pi)
            Rt = sample.get_rotation(t, twist).astype(np.float32)

            # tilt around axis in plane perp to t
            phi = rng.uniform(0.0, 2.0*np.pi)
            axis = (np.cos(phi) * e1 + np.sin(phi) * e2)
            if mode == "march-dollase":
                # inverse-CDF draw of the March-Dollase tilt angle
                angle = float(np.interp(rng.uniform(0.0, 1.0), md_cdf, md_alpha))
            else:
                angle = abs(rng.normal(loc=0.0, scale=spread_rad))
            Rtilt = sample.get_rotation(axis, angle).astype(np.float32)

            R[g] = (Rtilt @ R0 @ Rt).astype(np.float32)
        return R

    @staticmethod
    def _rotate_material_like(material, R):
        """
        Construct a lightweight material-like object with rotated lattice.
        """
        # R is 3x3 in sample frame
        mat = type("MatLike", (), {})()
        # rotate lattice vectors (rows) -> lattice_matrix @ R.T
        mat.lattice_matrix = (np.asarray(material.lattice_matrix, dtype=np.float32) @ R.T).astype(np.float32)
        # rotate unit cell atom offsets
        mat.lattice_atom_cartesian = (np.asarray(material.lattice_atom_cartesian, dtype=np.float32) @ R.T).astype(np.float32)
        # copy-through scalars/arrays
        mat.lattice_volume = getattr(material, "lattice_volume", None)
        mat.species = np.asarray(getattr(material, "species", []))
        return mat

    @staticmethod
    def _voronoi_min_index_cpu(positions_np, seeds_np, pos_tile=2048, seed_tile=1024):
        """
        Return argmin seed index for each position (CPU, tiled).

        Works on blocks of `pos_tile` positions by `seed_tile` seeds, one
        coordinate at a time: squared differences are formed in float32 and
        accumulated in float64, the same arithmetic as a per-seed pass, with
        bounded memory and no Python loop per seed. Ties go to the lowest
        seed index.
        """
        positions_np = np.asarray(positions_np, dtype=np.float32)
        seeds_np = np.asarray(seeds_np, dtype=np.float32)
        N = positions_np.shape[0]
        G = seeds_np.shape[0]
        min_d2 = np.full((N,), np.inf, dtype=np.float64)
        min_idx = np.full((N,), -1, dtype=np.int32)
        for p0 in range(0, N, pos_tile):
            p1 = min(N, p0 + pos_tile)
            P = positions_np[p0:p1]
            rows = np.arange(p1 - p0)
            for s0 in range(0, G, seed_tile):
                s1 = min(G, s0 + seed_tile)
                S = seeds_np[s0:s1]
                d = P[:, 0:1] - S[None, :, 0]
                d *= d
                d2 = d.astype(np.float64)
                for k in (1, 2):
                    d = P[:, k:k + 1] - S[None, :, k]
                    d *= d
                    d2 += d
                j = np.argmin(d2, axis=1)
                best = d2[rows, j]
                better = best < min_d2[p0:p1]
                min_idx[p0:p1][better] = (s0 + j[better]).astype(np.int32)
                min_d2[p0:p1][better] = best[better]
        return min_idx

    @staticmethod
    def _voronoi_min_index_gpu(positions_cp, seeds_cp, seed_tile=512, pos_tile=None):
        """
        Argmin over seeds using GEMM tiles:
        d2 = ||p||^2[:,None] + ||s||^2[None,:] - 2 * P @ S^T
        Tiles over seeds and positions to control memory.
        """
        N = int(positions_cp.shape[0])
        G = int(seeds_cp.shape[0])

        # tile positions too if N is huge
        if pos_tile is None or pos_tile <= 0:
            pos_tile = N

        best_d2 = cp.full((N,), cp.inf, dtype=cp.float32)
        best_idx = cp.full((N,), -1, dtype=cp.int32)

        # Precompute norms once
        p2 = cp.sum(positions_cp * positions_cp, axis=1).astype(cp.float32)  # (N,)
        s2 = cp.sum(seeds_cp * seeds_cp, axis=1).astype(cp.float32)          # (G,)

        for p0 in range(0, N, pos_tile):
            p1 = min(p0 + pos_tile, N)
            P = positions_cp[p0:p1, :]                    # (nP, 3)
            p2_blk = p2[p0:p1]                            # (nP,)
            # local best for this position tile
            lbest_d2 = cp.full((p1 - p0,), cp.inf, dtype=cp.float32)
            lbest_idx = cp.full((p1 - p0,), -1, dtype=cp.int32)

            for s0 in range(0, G, seed_tile):
                s1 = min(s0 + seed_tile, G)
                S = seeds_cp[s0:s1, :]                    # (nS, 3)
                # (nP, nS) via cuBLAS
                PS = P @ S.T                              # float32 GEMM
                # d2_block = p2 + s2 - 2·PS (broadcasted)
                d2_blk = (p2_blk[:, None] + s2[s0:s1][None, :] - 2.0 * PS)

                # argmin across seeds in this tile
                idx_local = cp.argmin(d2_blk, axis=1)             # (nP,)
                d2_local  = d2_blk[cp.arange(p1 - p0), idx_local]

                # keep better results
                mask = d2_local < lbest_d2
                lbest_d2 = cp.where(mask, d2_local, lbest_d2)
                lbest_idx = cp.where(mask, (idx_local + s0).astype(cp.int32), lbest_idx)

            # commit tile results to global
            better = lbest_d2 < best_d2[p0:p1]
            best_d2[p0:p1] = cp.where(better, lbest_d2, best_d2[p0:p1])
            best_idx[p0:p1] = cp.where(better, lbest_idx, best_idx[p0:p1])

        return best_idx

    @staticmethod
    def _voronoi_assign_gpu_bounded(positions_cp, seeds_cp, memory_fraction=0.5):
        """
        Memory-bounded GPU Voronoi assignment using correct memory calculation.

        Guarantees GPU memory usage stays below memory_fraction of total GPU memory
        regardless of N (positions) or G (grains/seeds).

        Args:
            positions_cp: (N, 3) CuPy array of atom positions.
            seeds_cp: (G, 3) CuPy array of Voronoi seed positions.
            memory_fraction: Fraction of total GPU memory to use (default 0.5).

        Returns:
            cp.ndarray: (N,) int32 array of grain indices for each position.
        """
        N = int(positions_cp.shape[0])
        G = int(seeds_cp.shape[0])

        # Get available GPU memory
        budget_bytes = hardware.voronoi_budget(memory_fraction)

        # Fixed seed_tile (controls inner loop granularity)
        seed_tile = min(512, G)

        # Calculate pos_tile based on ACTUAL memory requirements:
        # Per iteration allocates: d2_blk + PS + intermediates
        # = pos_tile × seed_tile × (4 + 4 + 4) bytes ≈ pos_tile × seed_tile × 16 bytes
        # Plus: lbest_d2 (pos_tile × 4) + lbest_idx (pos_tile × 4) ≈ pos_tile × 8
        # Total per iteration ≈ pos_tile × (seed_tile × 16 + 8)
        bytes_per_pos_iteration = seed_tile * 16 + 8

        # Reserve memory for global arrays: best_d2 + best_idx = N × 8 bytes
        # And input arrays: positions (N × 12) + seeds (G × 12)
        reserved_bytes = N * 8 + N * 12 + G * 12
        available_bytes = max(budget_bytes - reserved_bytes, budget_bytes // 2)

        # Calculate safe pos_tile
        pos_tile = max(32768, available_bytes // max(bytes_per_pos_iteration, 1))
        pos_tile = min(pos_tile, N)  # Don't exceed actual positions

        return sample._voronoi_min_index_gpu(positions_cp, seeds_cp,
                                              seed_tile=seed_tile, pos_tile=pos_tile)

    @staticmethod
    def _voronoi_assign_gpu_streaming(positions_cp, seeds_cp, memory_fraction=0.5):
        """
        Fully streaming GPU Voronoi for arbitrarily large samples.

        Processes positions in sub-chunks, never allocating more than
        memory_fraction of GPU memory regardless of N or G.

        Args:
            positions_cp: (N, 3) CuPy array of atom positions.
            seeds_cp: (G, 3) CuPy array of Voronoi seed positions.
            memory_fraction: Fraction of total GPU memory to use (default 0.5).

        Returns:
            cp.ndarray: (N,) int32 array of grain indices for each position.
        """
        N = int(positions_cp.shape[0])
        G = int(seeds_cp.shape[0])

        budget_bytes = hardware.voronoi_budget(memory_fraction)

        seed_tile = min(512, G)

        # For streaming: we can only hold a portion of positions at a time
        # Each sub-chunk needs: positions (sub_N × 12) + best arrays (sub_N × 8)
        # Plus working memory for GEMM: sub_N × seed_tile × 16
        bytes_per_pos = 12 + 8 + seed_tile * 16  # ~8KB per position for seed_tile=512

        # Reserve for seeds array
        seeds_bytes = G * 12
        available_bytes = max(budget_bytes - seeds_bytes, budget_bytes // 2)

        # Calculate sub-chunk size
        sub_chunk_size = max(32768, available_bytes // max(bytes_per_pos, 1))
        sub_chunk_size = min(sub_chunk_size, N)

        # If sub_chunk covers all positions, use the faster non-streaming version
        if sub_chunk_size >= N:
            return sample._voronoi_assign_gpu_bounded(positions_cp, seeds_cp, memory_fraction)

        # Process in sub-chunks, accumulating results
        result_idx = cp.empty((N,), dtype=cp.int32)

        for start in range(0, N, sub_chunk_size):
            end = min(start + sub_chunk_size, N)
            pos_sub = positions_cp[start:end]

            # Compute Voronoi for this sub-chunk using the bounded version
            idx_sub = sample._voronoi_min_index_gpu(pos_sub, seeds_cp,
                                                     seed_tile=seed_tile,
                                                     pos_tile=end - start)
            result_idx[start:end] = idx_sub

            # Free intermediate memory
            del pos_sub, idx_sub
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

        return result_idx

    def _gpu_is_available(self):
        """
        Report whether a CUDA device is present and usable.

        Returns:
            bool: True if CuPy is importable and at least one device is visible.
        """
        if cp is None:
            return False
        try:
            return int(cp.cuda.runtime.getDeviceCount()) > 0
        except Exception as e:
            self._log("debug", f"[sample] GPU detection failed: {type(e).__name__}: {e}")
            return False

    def _voronoi_assign(self, positions, seeds, use_gpu=True):
        """
        Nearest-seed index for each position, on whichever backend fits.

        Args:
            positions: (N, 3) array of positions, NumPy or CuPy.
            seeds: (G, 3) array of seed positions on the same backend.
            use_gpu (bool, optional): Allow the CuPy path. Defaults to True.

        Returns:
            np.ndarray or cp.ndarray: Array of shape (N,), dtype int32, holding
            the grain index of each position, on the same backend as the input.
        """
        if use_gpu and (cp is not None) and isinstance(positions, cp.ndarray):
            return self._voronoi_assign_gpu_streaming(positions, seeds)
        return self._voronoi_min_index_cpu(positions, seeds)

    def _compute_grain_cell_bounds(self, n_probe=None, use_gpu=True):
        """
        Bounding box of every Voronoi cell, measured on a coarse probe grid.

        Each grain is built by enumerating its own rotated lattice, so it needs
        to know where its cell is. Enumerating over the whole sample for every
        grain would cost one pass per grain; probing the tessellation once gives
        each cell its own extent and the enumeration only has to cover that.

        The probe is deliberately padded by one and a half of its own spacing,
        so a cell whose extremes fall between probe points is still enclosed.

        Args:
            use_gpu (bool, optional): Use the CuPy path if available. Defaults to True.
            n_probe (int | None, optional): Probe points per axis. None (default)
                scales it as (100 * grain_count)^(1/3), a hundred probes per
                cell, with a floor of 72.

        Returns:
            tuple[np.ndarray, np.ndarray]: (lo, hi), each (G, 3) float64, clipped
            to the sample box.
        """
        seeds_np = np.asarray(self._grain_seeds, dtype=np.float32)
        G = int(seeds_np.shape[0])

        if n_probe is None:
            n_probe = max(72, int(np.ceil((100.0 * G) ** (1.0 / 3.0))))
        n_probe = int(n_probe)

        dims = np.asarray(self.dimensions, dtype=np.float64)
        box_min = np.asarray(self.offset, dtype=np.float64) - 0.5 * dims

        axes = [np.linspace(box_min[a], box_min[a] + dims[a], n_probe) for a in range(3)]
        probe = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        probe = probe.astype(np.float32)

        labels = None
        if use_gpu and self._gpu_is_available():
            try:
                labels = self._voronoi_assign_gpu_streaming(
                    cp.asarray(probe), cp.asarray(seeds_np)
                ).get()
            except Exception as e:
                self._log("debug", f"[sample] GPU cell probe failed, using CPU: {type(e).__name__}: {e}")
        if labels is None:
            labels = self._voronoi_min_index_cpu(probe, seeds_np)

        pad = 1.5 * dims / float(n_probe)

        # Cells smaller than the probe spacing catch no probe point and fall
        # back to the seed; every other cell gets the extent of its points
        mins, maxs, hit = self._label_extents(probe, labels, G)
        lo = np.where(hit[:, None], mins - pad, seeds_np.astype(np.float64) - pad)
        hi = np.where(hit[:, None], maxs + pad, seeds_np.astype(np.float64) + pad)
        n_missed = G - int(hit.sum())

        if n_missed > 0:
            self._log("normal", f"[sample] {n_missed} of {G} Voronoi cells were smaller than the "
                                f"{n_probe}-point probe; their bounds fall back to the seed")

        lo = np.maximum(lo, box_min)
        hi = np.minimum(hi, box_min + dims)
        return lo, hi

    @staticmethod
    def _label_extents(points, labels, n_labels):
        """
        Per-label coordinate minimum and maximum of a labelled point set.

        Sorts the labels once and reduces over each run, so the cost is one
        sort of the points rather than one pass over them per label.

        Args:
            points (np.ndarray): (N, 3) points.
            labels (np.ndarray): (N,) integer label of each point, in [0, n_labels).
            n_labels (int): Number of labels.

        Returns:
            tuple: (mins, maxs, hit); mins and maxs are (n_labels, 3) float64
            and are only meaningful where the (n_labels,) boolean hit is True.
        """
        labels = np.asarray(labels)
        points = np.asarray(points, dtype=np.float64)
        mins = np.zeros((int(n_labels), 3), dtype=np.float64)
        maxs = np.zeros((int(n_labels), 3), dtype=np.float64)
        hit = np.zeros(int(n_labels), dtype=bool)
        if labels.size == 0:
            return mins, maxs, hit
        order = np.argsort(labels, kind="stable")
        sorted_points = points[order]
        present, starts = np.unique(labels[order], return_index=True)
        mins[present] = np.minimum.reduceat(sorted_points, starts, axis=0)
        maxs[present] = np.maximum.reduceat(sorted_points, starts, axis=0)
        hit[present] = True
        return mins, maxs, hit

    @staticmethod
    def _grain_candidate_seeds(seeds_np, lo, hi):
        """
        For each cell, the only seeds that can claim a point inside its own box.

        A point p in cell g's bounding box lies at most R_g from seed g, so a
        seed s can only beat s_g at p if |s - s_g| <= |s - p| + |p - s_g| < 2 R_g.
        The bound is exact, so nothing is approximated, but testing that handful
        instead of every seed is what makes thousands of grains affordable.

        Args:
            seeds_np (np.ndarray): (G, 3) seed positions.
            lo (np.ndarray): (G, 3) lower cell bounds.
            hi (np.ndarray): (G, 3) upper cell bounds.

        Returns:
            list[np.ndarray]: Per grain, a sorted array of candidate seed indices.
        """
        from scipy.spatial import cKDTree

        seeds_np = np.asarray(seeds_np, dtype=np.float64)
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        corners = sample.get_unit_corners().astype(np.float64)

        # Farthest box corner from each seed, for all grains at once
        box_corners = lo[:, None, :] + corners[None, :, :] * (hi - lo)[:, None, :]
        radius = np.linalg.norm(box_corners - seeds_np[:, None, :], axis=2).max(axis=1)

        # Seeds within 2 R_g of seed g, through a tree instead of an all-pairs scan
        tree = cKDTree(seeds_np)
        near = tree.query_ball_point(seeds_np, r=2.0 * radius + 1.0e-9)
        return [np.sort(np.asarray(idx, dtype=np.int64)) for idx in near]

    def _build_grain_regions(self, use_gpu=True):
        """
        Split every Voronoi cell into generation regions of bounded volume.

        A region is one axis-aligned block of one grain's bounding box, no larger
        than `chunk_volume`; a general rotation makes the enumeration cover a
        somewhat larger index range than that, bounded by a factor of the order
        of sqrt(3) per axis. The region replaces the geometric chunk as the unit
        of work for polycrystals, because each grain carries its own rotated
        lattice and so cannot share one tiling with its neighbors.

        Blocks tile the bounding box exactly and are half-open in their upper
        bound, so a site landing on a shared face is emitted by one block only.

        Args:
            use_gpu (bool, optional): Use the CuPy path for the cell probe if
                available. Defaults to True.

        Returns:
            np.ndarray: (M, 7) float64 array; column 0 is the grain index and
            columns 1:4 and 4:7 are the region bounds.
        """
        lo, hi = self._compute_grain_cell_bounds(use_gpu=use_gpu)
        self._grain_cell_bounds = (lo, hi)
        self._grain_candidates = self._grain_candidate_seeds(self._grain_seeds, lo, hi)

        # Region edge from the chunk budget, in the same units as the box
        edge = float(self.chunk_volume) ** (1.0 / 3.0)

        regions = []
        for g in range(lo.shape[0]):
            extent = hi[g] - lo[g]
            if np.any(extent <= 0.0):
                continue
            n_blocks = np.maximum(1, np.ceil(extent / edge).astype(np.int64))
            step = extent / n_blocks
            for i in range(int(n_blocks[0])):
                for j in range(int(n_blocks[1])):
                    for k in range(int(n_blocks[2])):
                        start = lo[g] + step * np.array([i, j, k], dtype=np.float64)
                        regions.append(np.concatenate(
                            ([float(g)], start, np.minimum(start + step, hi[g]))
                        ))

        self._grain_regions = np.asarray(regions, dtype=np.float64).reshape(-1, 7)
        self._log("normal", f"[sample] Polycrystal: {lo.shape[0]} grains mapped to "
                            f"{self._grain_regions.shape[0]} generation regions")
        return self._grain_regions

    def _rotated_lattice_in_box(self, material, R, lo, hi, use_gpu=True):
        """
        Sites of the R-rotated lattice that fall inside an axis-aligned box.

        The lattice vectors are the rows of `lattice_matrix`, so a lattice point
        with cell indices n sits at (n @ lattice_matrix) @ R.T once the grain is
        rotated. Working back through R gives the range of cell indices that can
        reach the box; a general rotation inflates that range beyond the box
        itself, which is why the caller keeps the boxes bounded.

        Args:
            material: Material object with `lattice_matrix` (rows a, b, c) and
                `lattice_atom_cartesian`.
            R (np.ndarray): 3x3 crystal-to-sample rotation for this grain.
            lo (array-like): Length-3 lower corner of the box.
            hi (array-like): Length-3 upper corner of the box.
            use_gpu (bool, optional): Use the CuPy path if available. Defaults to True.

        Returns:
            tuple: (positions, mask, site_count) where positions holds every
            enumerated site, mask selects those inside the box, and site_count is
            the number of unit cells enumerated.
        """
        xp = cp if (use_gpu and (cp is not None)) else np

        R = np.asarray(R, dtype=np.float64)
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)

        # Rotate the unit cell once, so the enumeration below runs in the frame
        # the atoms are wanted in and the lattice vectors stay its rows
        lattice = np.asarray(material.lattice_matrix, dtype=np.float64) @ R.T
        basis = np.asarray(material.lattice_atom_cartesian, dtype=np.float64) @ R.T

        # Cell-index range that can reach the box
        corners = lo + self.get_unit_corners().astype(np.float64) * (hi - lo)
        frac = corners @ np.linalg.inv(lattice)
        n_lo = np.floor(frac.min(axis=0)).astype(np.int64) - 1
        n_hi = np.ceil(frac.max(axis=0)).astype(np.int64) + 1

        grid = self.get_flat_grid(n_hi - n_lo + 1, use_gpu=(xp is cp))
        grid = grid + xp.asarray(n_lo, dtype=xp.float32)

        # n0*a + n1*b + n2*c, written out rather than as an (N, 3) @ (3, 3)
        # product: that product enters BLAS, which several threads cannot always
        # safely enter at once, and one thread per region is how this is called
        lattice_x = xp.asarray(lattice, dtype=xp.float32)
        cells = (grid[:, 0:1] * lattice_x[0]
                 + grid[:, 1:2] * lattice_x[1]
                 + grid[:, 2:3] * lattice_x[2])

        basis_x = xp.asarray(basis, dtype=xp.float32)
        positions = (cells[:, None, :] + basis_x[None, :, :]).reshape(-1, 3)

        # Half-open in the upper bound: neighboring blocks of the same cell
        # share a face, and a site landing exactly on one must be emitted once
        lo_x = xp.asarray(lo, dtype=xp.float32)
        hi_x = xp.asarray(hi, dtype=xp.float32)
        mask = xp.all((positions >= lo_x) & (positions < hi_x), axis=1)

        return positions, mask, int(cells.shape[0])

    def _generate_grain_region(self, material, region_idx, use_gpu=True, species_rng=None):
        """
        Generate the atoms of one grain that fall inside one generation region.

        The Voronoi cell stays fixed in the sample frame and the grain's own
        rotated lattice is enumerated inside it, so the grains tile the box
        exactly: every site is claimed by the cell it actually falls in, and a
        grain neither leaves its cell nor overlaps its neighbors.

        Args:
            material: Material object with lattice data.
            region_idx (int): 0-based index into `_grain_regions`.
            use_gpu (bool, optional): Use the CuPy path if available. Defaults to True.
            species_rng (np.random.Generator | None, optional): Generator for
                the alloy species draw of this region (streaming mode). None
                uses the shared alloy generator.

        Returns:
            tuple: (positions, species) NumPy arrays for this region.
        """
        region = self._grain_regions[region_idx]
        g = int(region[0])
        lo = region[1:4]
        hi = region[4:7]

        gpu_available = (use_gpu and self._gpu_is_available())
        xp = cp if gpu_available else np
        R = np.asarray(self._grain_orientations[g], dtype=np.float64)

        positions, mask, site_count = self._rotated_lattice_in_box(
            material, R, lo, hi, use_gpu=gpu_available
        )

        # Ellipsoid samples discard everything outside the inscribed ellipsoid
        if getattr(self, '_sample_shape', 'box') == 'ellipsoid':
            semi = xp.asarray(np.asarray(self.dimensions, dtype=np.float64) * 0.5,
                              dtype=xp.float32)
            center = xp.asarray(np.asarray(self.offset, dtype=np.float64), dtype=xp.float32)
            norm_sq = (((positions[:, 0] - center[0]) / semi[0]) ** 2 +
                       ((positions[:, 1] - center[1]) / semi[1]) ** 2 +
                       ((positions[:, 2] - center[2]) / semi[2]) ** 2)
            mask = mask & (norm_sq <= 1.0)

        # Keep only the sites this grain's own cell claims
        candidates = self._grain_candidates[g]
        own = int(np.searchsorted(candidates, g))
        seeds_sub = xp.asarray(np.asarray(self._grain_seeds, dtype=np.float32)[candidates])

        inside = positions[mask, :]
        if inside.shape[0] > 0:
            labels = self._voronoi_assign(inside, seeds_sub, use_gpu=gpu_available)
            keep = (labels == own)
            selected = xp.flatnonzero(mask)[keep]
            mask = xp.zeros_like(mask)
            mask[selected] = True
            inside = inside[keep, :]

        mask_np = mask.get() if gpu_available else mask
        species = self._build_species(material.species, site_count, mask_np, rng=species_rng)
        positions_np = inside.get() if gpu_available else inside

        return np.asarray(positions_np, dtype=np.float32), species

    def _get_region_atom_count(self, material, region_idx, use_gpu=True):
        """
        Count atoms in a generation region without storing positions.

        Uses the same logic as _generate_grain_region but only returns the
        count, so the streaming mapping pass does not build species arrays (and
        so does not draw from the alloy RNG, which would leave the counting pass
        and the serving pass disagreeing).

        Args:
            material: Material object with lattice data.
            region_idx (int): 0-based index into `_grain_regions`.
            use_gpu (bool, optional): Use the CuPy path if available. Defaults to True.

        Returns:
            int: Number of atoms in this region.
        """
        region = self._grain_regions[region_idx]
        g = int(region[0])

        gpu_available = (use_gpu and self._gpu_is_available())
        xp = cp if gpu_available else np
        R = np.asarray(self._grain_orientations[g], dtype=np.float64)

        positions, mask, _ = self._rotated_lattice_in_box(
            material, R, region[1:4], region[4:7], use_gpu=gpu_available
        )

        if getattr(self, '_sample_shape', 'box') == 'ellipsoid':
            semi = xp.asarray(np.asarray(self.dimensions, dtype=np.float64) * 0.5,
                              dtype=xp.float32)
            center = xp.asarray(np.asarray(self.offset, dtype=np.float64), dtype=xp.float32)
            norm_sq = (((positions[:, 0] - center[0]) / semi[0]) ** 2 +
                       ((positions[:, 1] - center[1]) / semi[1]) ** 2 +
                       ((positions[:, 2] - center[2]) / semi[2]) ** 2)
            mask = mask & (norm_sq <= 1.0)

        candidates = self._grain_candidates[g]
        own = int(np.searchsorted(candidates, g))
        seeds_sub = xp.asarray(np.asarray(self._grain_seeds, dtype=np.float32)[candidates])

        inside = positions[mask, :]
        if inside.shape[0] == 0:
            return 0

        labels = self._voronoi_assign(inside, seeds_sub, use_gpu=gpu_available)
        return int((labels == own).sum())

    def generate_sample_poly(
        self,
        material,
        n_grains=None,
        voronoi_method="uniform",
        randomness_seed=None,
        orientation_mode="random",
        texture_axis=(0.0, 0.0, 1.0),
        texture_spread_deg=5.0,
        march_r=1.0,
        flush_size=100000000,
        use_gpu=True,
        gpu_streams=None,
        grain_workers=None,
        writer_threads=3,
        n_gpus=None,
        alloy_species=None,
        alloy_concentrations=None,
        alloy_seed=None
    ):
        """
        Generate and persist a polycrystalline sample using Voronoi grains.

        Each grain gets:
        - a Voronoi cell (from seeds provided or generated),
        - an orientation (random or textured),
        - its own rotated lattice, enumerated inside that cell's bounding box,
        - masking to the Voronoi region.

        The cell stays fixed in the sample frame while the lattice rotates
        inside it, so the grains tile the box exactly rather than carrying their
        cell walls around with them.

        Supports multi-GPU acceleration when n_gpus > 1.

        Args:
            material: object with lattice/unit-cell, see `generate_sample_single`.
            n_grains (int|None): if provided, defines or overrides number of grains.
                If seeds already exist via `input_voronoi_seed`, this may be None.
                If neither is set, defaults to 8.
            voronoi_method (str): 'uniform' (default) or 'random' when generating seeds.
            randomness_seed (int|None): RNG seed for reproducibility of seeds and, if
                needed, random orientations.
            orientation_mode (str): 'random' (default), 'textured', or 'march-dollase'.
            texture_axis (3,): for 'textured'/'march-dollase' modes, principal texture axis.
            texture_spread_deg (float): Gaussian stddev (degrees) of misorientation
                cone around `texture_axis` (small angle approx; 'textured' mode only).
            march_r (float): March-Dollase r parameter for 'march-dollase' mode.
                r=1 is isotropic; r<1 concentrates grain z-axes toward
                `texture_axis`, r>1 toward the perpendicular plane.
            flush_size (int): atoms per on-disk chunk.
            use_gpu (bool): enable GPU path if CuPy + device available.
            gpu_streams (int): CUDA streams for GPU path per GPU.
            grain_workers (int|None): CPU worker threads; default=min(G, os.cpu_count()).
            writer_threads (int): I/O worker threads.
            n_gpus (int, optional): Number of GPUs to use. Default (None) uses
                all available GPUs. Set to 1 to force single-GPU mode.
            alloy_species (list[str] | None, optional): Element symbols for
                random alloy assignment (e.g. ``["Fe", "Co"]``). Each atom site
                is randomly assigned one of these species instead of the CIF
                species. None (default) uses the CIF species.
            alloy_concentrations (list[float] | None, optional): Per-species
                probabilities (must sum to 1.0). Must match the length of
                ``alloy_species``. None defaults to equal probabilities.
            alloy_seed (int | None, optional): Seed for the random number
                generator used for alloy species assignment. None (default)
                gives non-deterministic results.

        Returns:
            None (writes chunked arrays and metadata to disk).
        """
        # Set up alloy mode if requested
        self._setup_alloy(alloy_species, alloy_concentrations, alloy_seed)

        self._sample_type = "poly"

        # Seeds and orientations draw from two independent streams of the same
        # root seed, so a grain's orientation is not a function of its position
        seed_streams = np.random.SeedSequence(
            None if randomness_seed is None else int(randomness_seed)
        ).spawn(2)

        # Seeds
        if self._grain_seeds is None:
            G = int(8 if (n_grains is None) else n_grains)
            self.generate_voronoi_seeds(G, method=voronoi_method, random_seed=seed_streams[0])
        else:
            G = int(self._grain_seeds.shape[0])
            if n_grains is not None and int(n_grains) != G:
                raise ValueError("n_grains does not match existing seed map")

        # Orientations
        if self._grain_orientations is None:
            R = self._orientation_matrices_from_mode(
                G,
                mode=orientation_mode,
                texture_axis=texture_axis,
                spread_deg=texture_spread_deg,
                random_seed=seed_streams[1],
                march_r=march_r
            )
            self._grain_orientations = R
        else:
            R = np.asarray(self._grain_orientations, dtype=np.float32)
            if R.shape[0] != G:
                raise ValueError("orientation map size does not match number of seeds")

        # Chunk geometry is not what a polycrystal generates over, but it is
        # what the chunk_positions/chunk_dimensions properties report, so it is
        # still computed; the generation unit is the grain region below
        self._chunk_positions, self._chunk_dimensions = self.get_chunk_positions(material)
        self._build_grain_regions(use_gpu=use_gpu)
        num_regions = int(self._grain_regions.shape[0])

        # STREAMING MODE: store material reference, compute mapping, and exit without writing files
        if self._streaming_mode:
            self._streaming_use_gpu = use_gpu  # Remember GPU preference for streaming
            self._streaming_material = material
            self._compute_streaming_chunk_mapping(material, flush_size)
            self._teardown_alloy()
            return

        flush_size = int(flush_size)

        # Bounded writer pool for chunk files
        def _write_chunk(idx, pos_arr, spc_arr):
            self.write_chunk_positions(pos_arr, idx)
            self.write_chunk_species(spc_arr, idx)
            return idx

        writer = _ChunkWriter(_write_chunk, writer_threads)

        buf_pos = None
        buf_spc = None
        fill = 0
        file_chunk_index = 0
        lock = threading.Lock()

        # Regions already accumulated; a GPU failure resumes with the rest
        done = set()

        def _accumulate_to_buffers(pos_np, spc_np, region_idx):
            nonlocal buf_pos, buf_spc, fill, file_chunk_index
            n = int(pos_np.shape[0])
            if n:
                spc_np = np.asarray(self._apply_custom_species(pos_np, spc_np, np))
            with lock:
                done.add(int(region_idx))
                if n == 0:
                    return
                if buf_pos is None:
                    buf_pos = np.empty((flush_size, 3), dtype=pos_np.dtype)
                    buf_spc = np.empty((flush_size,), dtype=spc_np.dtype)
                elif not np.can_cast(spc_np.dtype, buf_spc.dtype, casting="safe"):
                    # A longer label than the buffer holds (e.g. a custom
                    # species 'Si' on a 'C' host) or a wider code: widen the
                    # buffer rather than truncate the labels written to disk.
                    buf_spc = buf_spc.astype(np.promote_types(buf_spc.dtype, spc_np.dtype))

                start = 0
                while start < n:
                    space = flush_size - fill
                    take = (n - start) if (n - start) < space else space

                    buf_pos[fill:fill + take] = pos_np[start:start + take]
                    buf_spc[fill:fill + take] = spc_np[start:start + take]

                    fill += take
                    start += take

                    if fill == flush_size:
                        file_chunk_index += 1
                        writer.submit(file_chunk_index, buf_pos.copy(), buf_spc.copy())
                        fill = 0  # reset

        def _flush_tail():
            nonlocal fill, file_chunk_index
            with lock:
                if fill > 0:
                    file_chunk_index += 1
                    writer.submit(file_chunk_index, buf_pos[:fill].copy(), buf_spc[:fill].copy())
                    fill = 0

        try:
            # Decide if GPU is available, and how many
            gpu_ok = False
            available_gpus = 0
            if use_gpu and (cp is not None):
                try:
                    devices = hardware.gpu_devices()
                    available_gpus = len(devices)
                    gpu_ok = (available_gpus > 0)
                except Exception:
                    gpu_ok = False

            # Determine number of GPUs to use
            if n_gpus is None:
                use_n_gpus = max(1, available_gpus)
            else:
                use_n_gpus = min(int(n_gpus), available_gpus) if available_gpus > 0 else 0

            # Per-region generation: each region carries one grain's own rotated
            # lattice, cut to the Voronoi cell it actually falls in

            # Multi-GPU path: regions are sharded round-robin over the GPUs and
            # handed back to this thread in region order, so the file chunks do
            # not depend on which GPU finished first
            if gpu_ok and use_n_gpus > 1:
                try:
                    shards = hardware.split_round_robin(num_regions, devices[:use_n_gpus])

                    gpu_errors = [None] * use_n_gpus
                    results = _OrderedResults(window=hardware.host_chunk_slots(
                        hardware.bytes_per("gen_host_per_atom"), self.geometric_chunk_atoms(material),
                        2 * use_n_gpus, floor=use_n_gpus))

                    def gpu_worker_poly(dev_id, my_regions):
                        """Generate this GPU's regions and hand them over in order."""
                        produced = 0
                        try:
                            cp.cuda.Device(devices[dev_id]).use()

                            for region_idx in my_regions:
                                if results.stopped:
                                    break
                                pos_np, spc_np = self._generate_grain_region(
                                    material, region_idx, use_gpu=True
                                )
                                results.put(region_idx, (pos_np, spc_np))
                                produced += 1

                            try:
                                cp.get_default_memory_pool().free_all_blocks()
                            except Exception:
                                pass

                        except Exception as e:
                            gpu_errors[dev_id] = e
                            self._log("normal", f"[sample] GPU {dev_id} failed after {produced} of "
                                                f"{len(my_regions)} regions: {type(e).__name__}: {e}")
                            results.fail(my_regions[produced:])

                    threads = []
                    for dev_id in range(use_n_gpus):
                        if shards[dev_id]:
                            t = threading.Thread(
                                target=gpu_worker_poly,
                                args=(dev_id, shards[dev_id]),
                                name=f"GPU-{dev_id}"
                            )
                            t.start()
                            threads.append(t)

                    # Consume in region order
                    for i in range(num_regions):
                        item = results.take(i)
                        if item is None:
                            break
                        _accumulate_to_buffers(item[0], item[1], i)
                        del item

                    results.stop()
                    for t in threads:
                        t.join()

                    if any(e is not None for e in gpu_errors):
                        gpu_ok = False

                except Exception as e:
                    self._log("normal", f"[sample] multi-GPU generation failed, continuing on CPU: "
                                        f"{type(e).__name__}: {e}")
                    try:
                        for dev_id in range(use_n_gpus):
                            cp.cuda.Device(devices[dev_id]).use()
                            cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass
                    gpu_ok = False

            # Single-GPU path
            elif gpu_ok:
                try:
                    cp.cuda.Device(devices[0]).use()
                    for region_idx in range(num_regions):
                        pos_np, spc_np = self._generate_grain_region(
                            material, region_idx, use_gpu=True
                        )
                        _accumulate_to_buffers(pos_np, spc_np, region_idx)

                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass

                except Exception as e:
                    # GPU error -> the regions not yet accumulated go to the CPU path
                    self._log("normal", f"[sample] GPU generation failed after {len(done)} of "
                                        f"{num_regions} regions, continuing on CPU: {type(e).__name__}: {e}")
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass
                    gpu_ok = False

            if not gpu_ok:
                # CPU path: region-level parallelism over the regions still missing
                def _process_region_cpu(region_idx):
                    pos_np, spc_np = self._generate_grain_region(
                        material, region_idx, use_gpu=False
                    )
                    _accumulate_to_buffers(pos_np, spc_np, region_idx)

                remaining = sorted(set(range(num_regions)) - done)

                if grain_workers is None or int(grain_workers) <= 0:
                    try:
                        grain_workers = min(max(1, len(remaining)), os.cpu_count() or 1)
                    except Exception:
                        grain_workers = min(max(1, len(remaining)), 4)

                if len(remaining) > 1 and grain_workers > 1:
                    with ThreadPoolExecutor(max_workers=int(grain_workers), thread_name_prefix="grain") as pool:
                        futs = [pool.submit(_process_region_cpu, i) for i in remaining]
                        wait(futs, return_when=ALL_COMPLETED)
                        for f in futs:
                            f.result()
                else:
                    for i in remaining:
                        _process_region_cpu(i)

            # Flush and finalize; every write must succeed before the chunk
            # count is recorded
            _flush_tail()
            writer.finish()
        finally:
            writer.close()

        # update metadata
        self._chunk_total = int(file_chunk_index)
        # Persist the chunk count with the rest of the metadata so a reloaded
        # sample knows how many chunk files it has.
        self.write_sample_metadata()
        self._teardown_alloy()
        return
    # -------------------------------------

    # -------------------------------------
    # KNN search
    def build_cell_list_gpu(self, positions, r_cut):
        """
        Build a GPU cell list for neighbor searches with a cubic cutoff.

        Two-pass algorithm on GPU:
          1) Count pass assigns each point to a cell and atomically increments
             per-cell counts.
          2) Fill pass writes positions and original indices into cell-compacted
             arrays using per-cell write pointers.

        Args:
            positions (cp.ndarray): Array of shape (N, 3) with float32 positions
                on the device.
            r_cut (float): Desired real-space cutoff; used as the cubic cell size.

        Returns:
            tuple:
                - sorted_positions (cp.ndarray, shape (N, 3), float32)
                - sorted_indices (cp.ndarray, shape (N,), int32)
                - cell_start (cp.ndarray, shape (num_cells,), int32) exclusive starts
                - cell_end (cp.ndarray, shape (num_cells,), int32) exclusive ends
                - bounding_box_min (cp.ndarray, shape (3,), float32)
                - cell_size (float)
                - nx, ny, nz (int): Number of cells per axis.

        Notes:
            Requires CuPy, a CUDA device, and kernels built by
            :meth:`build_cell_list_count_kernel` and :meth:`build_cell_list_fill_kernel`.
        """
        N = positions.shape[0]
        if N == 0:
            # Return trivial arrays for an empty set
            return (cp.zeros((0,3), dtype=cp.float32),
                    cp.zeros((0,), dtype=cp.int32),
                    cp.zeros((0,), dtype=cp.int32),
                    cp.zeros((0,), dtype=cp.int32),
                    cp.array([0,0,0], dtype=cp.float32),
                    1.0, 0, 0, 0)

        # 1) Compute bounding box on GPU
        min_corner = cp.min(positions, axis=0)
        max_corner = cp.max(positions, axis=0)
        box_size = max_corner - min_corner

        # 2) Decide cell size = r_cut (cube cells)
        cell_size = max(r_cut, 1.0)

        # 3) Number of cells in each dimension
        nx = int(cp.ceil(box_size[0] / cell_size)) if box_size[0] > 0 else 1
        ny = int(cp.ceil(box_size[1] / cell_size)) if box_size[1] > 0 else 1
        nz = int(cp.ceil(box_size[2] / cell_size)) if box_size[2] > 0 else 1
        num_cells = nx*ny*nz

        # 4) Prepare arrays
        cell_indices = cp.zeros((N,), dtype=cp.int32)
        cell_counts  = cp.zeros((num_cells,), dtype=cp.int32)

        # We'll need a 3-element array for inv_cell_size
        inv_cell_size = cp.array([1.0/cell_size, 1.0/cell_size, 1.0/cell_size], dtype=cp.float32)

        threads_per_block = 256
        blocks = (N + threads_per_block - 1) // threads_per_block

        # 5) First pass: count how many points go into each cell
        cell_list_count_kernel = self.build_cell_list_count_kernel()
        cell_list_count_kernel(
            (blocks,), (threads_per_block,),
            (
                positions,
                min_corner,
                inv_cell_size,   # Must be a pointer of length 3
                nx, ny, nz,
                cell_indices,
                cell_counts,
                N
            )
        )

        # 6) Compute prefix sum (exclusive scan) of cell_counts
        cell_offsets = cp.cumsum(cell_counts, dtype=cp.int32)
        # shift right by 1 so cell_start[i] is the start of cell i
        cell_start = cp.zeros_like(cell_offsets)
        cell_start[1:] = cell_offsets[:-1]
        cell_start[0]  = 0
        cell_end = cell_offsets  # end = exclusive offset

        # 7) Create arrays for the sorted output
        sorted_positions = cp.zeros_like(positions)
        sorted_indices   = cp.zeros((N,), dtype=cp.int32)

        # 8) Second pass: fill compacted arrays using an atomic write pointer
        cell_offsets_copy = cp.array(cell_start, copy=True)

        cell_list_fill_kernel = self.build_cell_list_fill_kernel()
        cell_list_fill_kernel(
            (blocks,), (threads_per_block,),
            (
                positions,
                cell_indices,
                cell_offsets_copy,
                sorted_positions,
                sorted_indices,
                N
            )
        )

        return (sorted_positions,
                sorted_indices,
                cell_start,
                cell_end,
                min_corner,
                cell_size,
                nx, ny, nz)
    # -------------------------------------
        
    # -------------------------------------
    # Plotting
    def plot_sample(self, elev=0, azim=0):
        """
        Plot all chunks of the sample as a 3D scatter.

        Loads each chunk from disk on CPU, then plots the points using Matplotlib.

        Args:
            elev (float, optional): Elevation angle in degrees for the 3D view.
                Defaults to 0.
            azim (float, optional): Azimuth angle in degrees for the 3D view.
                Defaults to 0.

        Returns:
            tuple[matplotlib.figure.Figure, matplotlib.axes._subplots.Axes3DSubplot]:
                The created figure and 3D axes.
        """
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(8, 8))
        ax1 = fig.add_subplot(1, 1, 1, projection='3d')
        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")
        ax1.set_zlabel("Z")
        ax1.view_init(elev=elev, azim=azim)
        ax1.set_proj_type('ortho')
        ax1.axis('equal')
        plt.tight_layout()

        for i in range(self.chunk_total):
            positions_chunk_np = self.load_chunk_positions(i + 1, use_gpu=False)
            ax1.scatter(
                positions_chunk_np[:, 0],
                positions_chunk_np[:, 1],
                positions_chunk_np[:, 2],
                c='b', marker='.'
            )
        return fig, ax1
    
    def plot_sample_exterior(
        self,
        voxels=100,
        voxel_size=None,
        engine="auto",
        decimate=1,
        max_quads=500000,
        face_alpha=0.15,
        show_edges=True,
        elev=20,
        azim=-60,
        figsize=(8, 8)
    ):
        """
        Plot exterior voxels as complete cubes (6 faces per voxel) instead of only
        plotting boundary faces.

        Steps:
        1) Build an occupancy grid by streaming atom chunks.
        2) Identify exterior voxels (occupied cells touching an empty neighbor or
            lying on the domain boundary).
        3) Assemble 6 quads per selected exterior voxel, honoring decimation and
            max_quads budget.
        4) Render as a Poly3DCollection.

        Notes:
            - decimate applies at the voxel level (keep every nth exterior voxel).
            - max_quads caps total faces; since each voxel contributes 6 faces,
            the effective voxel cap is floor(max_quads/6).
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection as _Poly3DCollection

        # validation
        if self._chunk_total is None or int(self._chunk_total) <= 0:
            raise ValueError("No on-disk chunks found. Generate or import sample first.")
        if self._dimensions is None or self._offset is None:
            raise ValueError("Sample dimensions/offset are not initialized.")

        # choose backend
        use_gpu = False
        if engine not in ("auto", "gpu", "cpu"):
            engine = "auto"
        if engine in ("auto", "gpu") and (cp is not None):
            try:
                use_gpu = (int(cp.cuda.runtime.getDeviceCount()) > 0)
            except Exception:
                use_gpu = False

        # grid setup
        dims = np.asarray(self.dimensions, dtype=np.float32)
        if np.any(dims <= 0):
            raise ValueError("Invalid sample dimensions.")
        box_min = np.asarray(self.offset - 0.5 * dims, dtype=np.float32)
        box_max = box_min + dims

        if voxel_size is not None and float(voxel_size) > 0.0:
            nx, ny, nz = np.ceil(dims / float(voxel_size)).astype(np.int64)
        else:
            scale = float(voxels) / float(dims.max())
            nx, ny, nz = np.ceil(dims * scale).astype(np.int64)

        nx = int(max(nx, 1))
        ny = int(max(ny, 1))
        nz = int(max(nz, 1))
        hx, hy, hz = dims[0] / nx, dims[1] / ny, dims[2] / nz

        if use_gpu:
            occ = cp.zeros((nx, ny, nz), dtype=cp.bool_)
            box_min_xp = cp.asarray(box_min, dtype=cp.float32)
        else:
            occ = np.zeros((nx, ny, nz), dtype=np.bool_)
            box_min_xp = box_min  # numpy

        # stream chunks -> fill voxel occupancy
        def _accumulate_voxels_gpu(pos_cp):
            if pos_cp.size == 0:
                return
            idxf = (pos_cp - box_min_xp) / cp.asarray([hx, hy, hz], dtype=cp.float32)
            idx = cp.floor(idxf).astype(cp.int64)
            idx[:, 0] = cp.clip(idx[:, 0], 0, nx - 1)
            idx[:, 1] = cp.clip(idx[:, 1], 0, ny - 1)
            idx[:, 2] = cp.clip(idx[:, 2], 0, nz - 1)
            lin = (idx[:, 0] * (ny * nz) + idx[:, 1] * nz + idx[:, 2]).astype(cp.int64)
            lin = cp.unique(lin)
            occ.ravel()[lin] = True

        def _accumulate_voxels_cpu(pos_np):
            if pos_np.size == 0:
                return
            idxf = (pos_np - box_min) / np.array([hx, hy, hz], dtype=np.float32)
            idx = np.floor(idxf).astype(np.int64)
            idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
            idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
            idx[:, 2] = np.clip(idx[:, 2], 0, nz - 1)
            lin = (idx[:, 0] * (ny * nz) + idx[:, 1] * nz + idx[:, 2]).astype(np.int64)
            lin = np.unique(lin)
            occ.ravel()[lin] = True

        for i in range(int(self.chunk_total)):
            try:
                pos = self.load_chunk_positions(i + 1, use_gpu=use_gpu)
            except Exception:
                if use_gpu:
                    # fallback to CPU for this chunk
                    pos = self.load_chunk_positions(i + 1, use_gpu=False)
                    _accumulate_voxels_cpu(pos)
                    continue
                else:
                    raise
            if use_gpu and isinstance(pos, cp.ndarray):
                _accumulate_voxels_gpu(pos)
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            else:
                _accumulate_voxels_cpu(pos)

        # identify exterior voxels (occupied and touching empty or domain)
        if use_gpu:
            lib = cp
        else:
            lib = np

        o = occ
        ext_mask = lib.zeros_like(o, dtype=bool)

        # neighbors along x
        ext_mask[:-1, :, :] |= o[:-1, :, :] & ~o[1:, :, :]
        ext_mask[1:,  :, :] |= o[1:,  :, :] & ~o[:-1, :, :]
        # neighbors along y
        ext_mask[:, :-1, :] |= o[:, :-1, :] & ~o[:, 1:, :]
        ext_mask[:, 1:,  :] |= o[:, 1:,  :] & ~o[:, :-1, :]
        # neighbors along z
        ext_mask[:, :, :-1] |= o[:, :, :-1] & ~o[:, :, 1:]
        ext_mask[:, :, 1:]  |= o[:, :, 1:]  & ~o[:, :, :-1]

        # domain boundaries (occupied at boundary is exterior)
        ext_mask[0,   :, :] |= o[0,   :, :]
        ext_mask[-1,  :, :] |= o[-1,  :, :]
        ext_mask[:, 0,  :] |= o[:, 0,  :]
        ext_mask[:, -1, :] |= o[:, -1, :]
        ext_mask[:, :, 0] |= o[:, :, 0]
        ext_mask[:, :, -1] |= o[:, :, -1]

        # gather exterior voxel indices to host
        ext_idx = lib.argwhere(ext_mask)
        if use_gpu:
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
            ext_idx = ext_idx.get()
        ext_idx = np.asarray(ext_idx, dtype=np.int64)

        # decimate at voxel level
        if int(decimate) > 1 and ext_idx.shape[0] > 0:
            ext_idx = ext_idx[::int(decimate), :]

        # enforce face budget via voxel cap (6 faces per voxel)
        total_voxels_before = int(ext_idx.shape[0])
        total_quads_before = 6 * total_voxels_before
        if max_quads is not None and int(max_quads) >= 0 and total_voxels_before > 0:
            voxel_cap = int(max_quads) // 6
            if voxel_cap > 0 and total_voxels_before > voxel_cap:
                sel = np.linspace(0, total_voxels_before - 1, voxel_cap, dtype=np.int64)
                ext_idx = ext_idx[sel, :]
            elif voxel_cap == 0:
                ext_idx = ext_idx[:0, :]

        M = int(ext_idx.shape[0])
        if M == 0:
            # Nothing exterior; draw empty box for reference
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(1, 1, 1, projection="3d")
            ax.set_xlim([box_min[0], box_max[0]])
            ax.set_ylim([box_min[1], box_max[1]])
            ax.set_zlim([box_min[2], box_max[2]])
            ax.view_init(elev=elev, azim=azim)
            ax.set_proj_type("ortho")
            ax.set_title("No exterior voxels detected")
            return fig, ax, {
                "grid_shape": (nx, ny, nz),
                "voxel_size": (hx, hy, hz),
                "quads_kept": 0,
                "quads_total_before_decimate": int(total_quads_before),
            }

        # build 6 faces per selected voxel (vectorized on CPU)
        i = ext_idx[:, 0]
        j = ext_idx[:, 1]
        k = ext_idx[:, 2]

        x0 = box_min[0] + i.astype(np.float64) * hx
        x1 = x0 + hx
        y0 = box_min[1] + j.astype(np.float64) * hy
        y1 = y0 + hy
        z0 = box_min[2] + k.astype(np.float64) * hz
        z1 = z0 + hz

        # helper to stack corners for a face
        def _face(a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3):
            v0 = np.stack([a0, b0, c0], axis=1)
            v1 = np.stack([a1, b1, c1], axis=1)
            v2 = np.stack([a2, b2, c2], axis=1)
            v3 = np.stack([a3, b3, c3], axis=1)
            return np.stack([v0, v1, v2, v3], axis=1)

        # six faces per voxel
        f_x0 = _face(x0, y0, z0,  x0, y1, z0,  x0, y1, z1,  x0, y0, z1)
        f_x1 = _face(x1, y0, z0,  x1, y0, z1,  x1, y1, z1,  x1, y1, z0)
        f_y0 = _face(x0, y0, z0,  x1, y0, z0,  x1, y0, z1,  x0, y0, z1)
        f_y1 = _face(x0, y1, z0,  x0, y1, z1,  x1, y1, z1,  x1, y1, z0)
        f_z0 = _face(x0, y0, z0,  x0, y1, z0,  x1, y1, z0,  x1, y0, z0)
        f_z1 = _face(x0, y0, z1,  x1, y0, z1,  x1, y1, z1,  x0, y1, z1)

        quads = np.concatenate([f_x0, f_x1, f_y0, f_y1, f_z0, f_z1], axis=0).astype(np.float32)

        # safety trim in case of rounding up
        if quads.shape[0] > int(max_quads):
            step = int(np.ceil(quads.shape[0] / max(1, int(max_quads))))
            quads = quads[::step, :]

        # plot
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(1, 1, 1, projection="3d")

        quads_plot = quads.get() if hasattr(quads, "get") else quads
        poly = _Poly3DCollection(quads_plot, linewidths=(0.2 if show_edges else 0.0))
        poly.set_edgecolor("k" if show_edges else (0, 0, 0, 0))
        poly.set_facecolor((0.7, 0.8, 1.0, float(face_alpha)) if face_alpha > 0 else (0, 0, 0, 0))
        ax.add_collection3d(poly)

        ax.set_xlim([box_min[0], box_max[0]])
        ax.set_ylim([box_min[1], box_max[1]])
        ax.set_zlim([box_min[2], box_max[2]])
        try:
            ax.set_box_aspect(dims)
        except Exception:
            pass
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_proj_type("ortho")
        plt.tight_layout()

        info = {
            "grid_shape": (nx, ny, nz),
            "voxel_size": (hx, hy, hz),
            "quads_kept": int(quads.shape[0]),
            "quads_total_before_decimate": int(total_quads_before),
        }
        return fig, ax, info
    
    def plot_grains(
        self,
        voxels=120,
        voxel_size=None,
        engine="auto",
        decimate=1,
        max_quads=800000,
        face_alpha=0.35,
        show_edges=False,
        show_seeds=True,
        label_orientations=True,
        elev=20,
        azim=-60,
        figsize=(12, 8),
        cmap_name="tab20"
    ):
        """
        Plot Voronoi grains (cells) as colored surfaces inside the sample box.

        The volume is discretized to a regular grid; each voxel center is assigned
        to the nearest Voronoi seed; inter-voxel boundaries between different grain
        ids are surfaced and colored by grain id. If there are < 10 grains and
        label_orientations=True, a label is placed near each seed showing the
        grain's number. Each orientation is then displayed in a legend as Euler ZYX 
        (yaw, pitch, roll) in degrees.

        Args:
            voxels (int): Target voxels across the longest box edge (ignored if
                voxel_size provided). Higher gives finer cell surfaces.
            voxel_size (float | None): If given, edge length of voxels in position units.
            engine (str): "auto" (default), "gpu", or "cpu" for the seed assignment step.
            decimate (int): Keep every nth face during plotting. 1 = keep all.
            max_quads (int): Global cap on number of quads to draw.
            face_alpha (float): Face opacity in [0,1].
            show_edges (bool): Draw polygon edges.
            show_seeds (bool): Plot seed markers.
            label_orientations (bool): If True and grain_count < 10, annotate Euler angles.
            elev, azim (float): Matplotlib 3D view angles in degrees.
            figsize (tuple): Figure size (width, height).
            cmap_name (str): Name of matplotlib colormap for grain colors.

        Returns:
            (fig, ax, info) where:
                - fig: matplotlib Figure
                - ax:  3D Axes
                - info: dict with details (grid_shape, voxel_size, grains, faces_kept, engine_used)

        Raises:
            ValueError: If seeds are missing or sample geometry is not initialized.
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection as _Poly3DCollection
        import matplotlib.cm as cm
        import matplotlib.patches as mpatches

        # validations
        if not hasattr(self, "_dimensions") or self._dimensions is None or not hasattr(self, "_offset") or self._offset is None:
            raise ValueError("Sample dimensions/offset not initialized. Create or load metadata first.")
        if not hasattr(self, "_grain_seeds") or self._grain_seeds is None:
            raise ValueError("No Voronoi seeds present. Call generate_voronoi_seeds(...) or input_voronoi_seed(...).")

        seeds_np = np.asarray(self._grain_seeds, dtype=np.float32).reshape(-1, 3)
        G = int(seeds_np.shape[0])

        use_gpu = False
        if engine not in ("auto", "gpu", "cpu"):
            engine = "auto"
        if engine in ("auto", "gpu") and (cp is not None):
            try:
                use_gpu = (int(cp.cuda.runtime.getDeviceCount()) > 0)
            except Exception:
                use_gpu = False

        dims = np.asarray(self.dimensions, dtype=np.float32)
        box_min = (self.offset - 0.5 * dims).astype(np.float32)
        box_max = box_min + dims

        # grid setup (nx, ny, nz)
        if voxel_size is not None and float(voxel_size) > 0.0:
            nx, ny, nz = np.ceil(dims / float(voxel_size)).astype(np.int64)
        else:
            scale = float(voxels) / float(dims.max())
            nx, ny, nz = np.ceil(dims * scale).astype(np.int64)

        nx = int(max(nx, 1))
        ny = int(max(ny, 1))
        nz = int(max(nz, 1))
        hx, hy, hz = dims[0] / nx, dims[1] / ny, dims[2] / nz

        # nearest seed argmin (streaming over seeds)
        def _argmin_seeds_cpu(positions_np, seeds_np_local):
            N = int(positions_np.shape[0])
            min_d2 = np.full((N,), np.inf, dtype=np.float64)
            min_idx = np.full((N,), -1, dtype=np.int32)
            for g in range(seeds_np_local.shape[0]):
                d = positions_np - seeds_np_local[g][None, :]
                d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
                mask = d2 < min_d2
                min_idx[mask] = g
                min_d2[mask] = d2[mask]
            return min_idx

        def _argmin_seeds_gpu(positions_cp, seeds_np_local):
            seeds_cp = cp.asarray(seeds_np_local, dtype=cp.float32)
            N = int(positions_cp.shape[0])
            min_d2 = cp.full((N,), cp.inf, dtype=cp.float32)
            min_idx = cp.full((N,), -1, dtype=cp.int32)
            for g in range(int(seeds_cp.shape[0])):
                d = positions_cp - seeds_cp[g, :][None, :]
                d2 = cp.sum(d * d, axis=1, dtype=cp.float32)
                mask = d2 < min_d2
                min_idx = cp.where(mask, g, min_idx)
                min_d2 = cp.where(mask, d2, min_d2)
            return min_idx

        # voxel centers to Voronoi id per cell
        if use_gpu:
            centers_ijk = self.get_flat_grid((nx, ny, nz), use_gpu=True)
            centers = centers_ijk * cp.asarray([hx, hy, hz], dtype=cp.float32) + \
                    (cp.asarray(box_min, dtype=cp.float32) + cp.asarray([0.5*hx, 0.5*hy, 0.5*hz], dtype=cp.float32))
            try:
                gids_flat = _argmin_seeds_gpu(centers, seeds_np)
            except Exception:
                centers_np = centers.get()
                gids_flat = _argmin_seeds_cpu(centers_np, seeds_np)
                use_gpu = False
            else:
                gids_flat = gids_flat.get()
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
        else:
            centers_ijk = self.get_flat_grid((nx, ny, nz), use_gpu=False)
            centers = centers_ijk * np.array([hx, hy, hz], dtype=np.float32) + \
                    (box_min + np.array([0.5*hx, 0.5*hy, 0.5*hz], dtype=np.float32))
            gids_flat = _argmin_seeds_cpu(centers, seeds_np)

        labels = gids_flat.reshape(nx, ny, nz)

        # face assembly utilities
        def _group_quads_by_grain(gids, quads_arr):
            out = {}
            if gids.size == 0:
                return out
            u = np.unique(gids)
            for gr in u:
                sel = (gids == gr)
                out[int(gr)] = quads_arr[sel, :, :]
            return out

        def _merge_group(dst, src):
            for k, v in src.items():
                if k in dst:
                    dst[k] = np.concatenate([dst[k], v], axis=0)
                else:
                    dst[k] = v

        def _faces_x_different(labels3d):
            m = labels3d[:-1, :, :] != labels3d[1:, :, :]
            i0, j0, k0 = np.where(m)
            if i0.size == 0:
                return {}
            g = labels3d[i0, j0, k0]
            xp = box_min[0] + (i0.astype(np.float64) + 1.0) * hx
            y0 = box_min[1] + j0.astype(np.float64) * hy
            y1 = y0 + hy
            z0 = box_min[2] + k0.astype(np.float64) * hz
            z1 = z0 + hz
            v0 = np.stack([xp, y0, z0], axis=1)
            v1 = np.stack([xp, y1, z0], axis=1)
            v2 = np.stack([xp, y1, z1], axis=1)
            v3 = np.stack([xp, y0, z1], axis=1)
            quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
            return _group_quads_by_grain(g, quads)

        def _faces_y_different(labels3d):
            m = labels3d[:, :-1, :] != labels3d[:, 1:, :]
            i0, j0, k0 = np.where(m)
            if i0.size == 0:
                return {}
            g = labels3d[i0, j0, k0]
            yp = box_min[1] + (j0.astype(np.float64) + 1.0) * hy
            x0 = box_min[0] + i0.astype(np.float64) * hx
            x1 = x0 + hx
            z0 = box_min[2] + k0.astype(np.float64) * hz
            z1 = z0 + hz
            v0 = np.stack([x0, yp, z0], axis=1)
            v1 = np.stack([x1, yp, z0], axis=1)
            v2 = np.stack([x1, yp, z1], axis=1)
            v3 = np.stack([x0, yp, z1], axis=1)
            quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
            return _group_quads_by_grain(g, quads)

        def _faces_z_different(labels3d):
            m = labels3d[:, :, :-1] != labels3d[:, :, 1:]
            i0, j0, k0 = np.where(m)
            if i0.size == 0:
                return {}
            g = labels3d[i0, j0, k0]
            zp = box_min[2] + (k0.astype(np.float64) + 1.0) * hz
            x0 = box_min[0] + i0.astype(np.float64) * hx
            x1 = x0 + hx
            y0 = box_min[1] + j0.astype(np.float64) * hy
            y1 = y0 + hy
            v0 = np.stack([x0, y0, zp], axis=1)
            v1 = np.stack([x1, y0, zp], axis=1)
            v2 = np.stack([x1, y1, zp], axis=1)
            v3 = np.stack([x0, y1, zp], axis=1)
            quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
            return _group_quads_by_grain(g, quads)

        def _faces_domain_boundaries(labels3d):
            out = {}
            # x min
            if nx > 0:
                i = 0
                j_idx, k_idx = np.indices((ny, nz))
                g = labels3d[i, j_idx.ravel(), k_idx.ravel()]
                x = np.full(g.size, box_min[0], dtype=np.float64)
                y0 = box_min[1] + j_idx.ravel().astype(np.float64) * hy
                y1 = y0 + hy
                z0 = box_min[2] + k_idx.ravel().astype(np.float64) * hz
                z1 = z0 + hz
                v0 = np.stack([x, y0, z0], axis=1)
                v1 = np.stack([x, y1, z0], axis=1)
                v2 = np.stack([x, y1, z1], axis=1)
                v3 = np.stack([x, y0, z1], axis=1)
                quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
                _merge_group(out, _group_quads_by_grain(g, quads))
            # x max
            if nx > 0:
                i = nx - 1
                j_idx, k_idx = np.indices((ny, nz))
                g = labels3d[i, j_idx.ravel(), k_idx.ravel()]
                x = np.full(g.size, box_min[0] + nx * hx, dtype=np.float64)
                y0 = box_min[1] + j_idx.ravel().astype(np.float64) * hy
                y1 = y0 + hy
                z0 = box_min[2] + k_idx.ravel().astype(np.float64) * hz
                z1 = z0 + hz
                v0 = np.stack([x, y0, z0], axis=1)
                v1 = np.stack([x, y0, z1], axis=1)
                v2 = np.stack([x, y1, z1], axis=1)
                v3 = np.stack([x, y1, z0], axis=1)
                quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
                _merge_group(out, _group_quads_by_grain(g, quads))
            # y min
            if ny > 0:
                j = 0
                i_idx, k_idx = np.indices((nx, nz))
                g = labels3d[i_idx.ravel(), j, k_idx.ravel()]
                y = np.full(g.size, box_min[1], dtype=np.float64)
                x0 = box_min[0] + i_idx.ravel().astype(np.float64) * hx
                x1 = x0 + hx
                z0 = box_min[2] + k_idx.ravel().astype(np.float64) * hz
                z1 = z0 + hz
                v0 = np.stack([x0, y, z0], axis=1)
                v1 = np.stack([x1, y, z0], axis=1)
                v2 = np.stack([x1, y, z1], axis=1)
                v3 = np.stack([x0, y, z1], axis=1)
                quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
                _merge_group(out, _group_quads_by_grain(g, quads))
            # y max
            if ny > 0:
                j = ny - 1
                i_idx, k_idx = np.indices((nx, nz))
                g = labels3d[i_idx.ravel(), j, k_idx.ravel()]
                y = np.full(g.size, box_min[1] + ny * hy, dtype=np.float64)
                x0 = box_min[0] + i_idx.ravel().astype(np.float64) * hx
                x1 = x0 + hx
                z0 = box_min[2] + k_idx.ravel().astype(np.float64) * hz
                z1 = z0 + hz
                v0 = np.stack([x0, y, z0], axis=1)
                v1 = np.stack([x0, y, z1], axis=1)
                v2 = np.stack([x1, y, z1], axis=1)
                v3 = np.stack([x1, y, z0], axis=1)
                quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
                _merge_group(out, _group_quads_by_grain(g, quads))
            # z min
            if nz > 0:
                k = 0
                i_idx, j_idx = np.indices((nx, ny))
                g = labels3d[i_idx.ravel(), j_idx.ravel(), k]
                z = np.full(g.size, box_min[2], dtype=np.float64)
                x0 = box_min[0] + i_idx.ravel().astype(np.float64) * hx
                x1 = x0 + hx
                y0 = box_min[1] + j_idx.ravel().astype(np.float64) * hy
                y1 = y0 + hy
                v0 = np.stack([x0, y0, z], axis=1)
                v1 = np.stack([x1, y0, z], axis=1)
                v2 = np.stack([x1, y1, z], axis=1)
                v3 = np.stack([x0, y1, z], axis=1)
                quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
                _merge_group(out, _group_quads_by_grain(g, quads))
            # z max
            if nz > 0:
                k = nz - 1
                i_idx, j_idx = np.indices((nx, ny))
                g = labels3d[i_idx.ravel(), j_idx.ravel(), k]
                z = np.full(g.size, box_min[2] + nz * hz, dtype=np.float64)
                x0 = box_min[0] + i_idx.ravel().astype(np.float64) * hx
                x1 = x0 + hx
                y0 = box_min[1] + j_idx.ravel().astype(np.float64) * hy
                y1 = y0 + hy
                v0 = np.stack([x0, y0, z], axis=1)
                v1 = np.stack([x0, y1, z], axis=1)
                v2 = np.stack([x1, y1, z], axis=1)
                v3 = np.stack([x1, y0, z], axis=1)
                quads = np.stack([v0, v1, v2, v3], axis=1).astype(np.float32)
                _merge_group(out, _group_quads_by_grain(g, quads))
            return out

        faces_by_grain = {}
        _merge_group(faces_by_grain, _faces_x_different(labels))
        _merge_group(faces_by_grain, _faces_y_different(labels))
        _merge_group(faces_by_grain, _faces_z_different(labels))
        _merge_group(faces_by_grain, _faces_domain_boundaries(labels))

        # Decimate and cap faces
        def _count_faces(d):
            return int(sum(arr.shape[0] for arr in d.values()))
        total_faces = _count_faces(faces_by_grain)

        if int(decimate) > 1:
            step = int(decimate)
            for gk in list(faces_by_grain.keys()):
                faces_by_grain[gk] = faces_by_grain[gk][::step, :, :]

        total_faces = _count_faces(faces_by_grain)
        if max_quads is not None and int(max_quads) >= 0 and total_faces > int(max_quads):
            step = int(np.ceil(total_faces / float(int(max_quads))))
            for gk in list(faces_by_grain.keys()):
                faces_by_grain[gk] = faces_by_grain[gk][::step, :, :]
            total_faces = _count_faces(faces_by_grain)

        # ---- plot
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        try:
            ax.set_box_aspect(dims)
        except Exception:
            pass
        ax.set_xlim([box_min[0], box_max[0]])
        ax.set_ylim([box_min[1], box_max[1]])
        ax.set_zlim([box_min[2], box_max[2]])
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.view_init(elev=elev, azim=azim)
        ax.set_proj_type("ortho")

        cmap = cm.get_cmap(cmap_name, max(G, 1))
        def _color_for_gid(gid):
            return cmap(int(gid) % max(G, 1))

        # draw faces per grain
        for gk, quads in faces_by_grain.items():
            if quads.size == 0:
                continue
            poly = _Poly3DCollection(quads, linewidths=(0.2 if show_edges else 0.0))
            poly.set_edgecolor("k" if show_edges else (0, 0, 0, 0))
            base = _color_for_gid(gk)
            rgba = (base[0], base[1], base[2], float(face_alpha))
            poly.set_facecolor(rgba)
            ax.add_collection3d(poly)

        # seed markers
        if show_seeds:
            ax.scatter(seeds_np[:, 0], seeds_np[:, 1], seeds_np[:, 2], c="k", s=12, marker="o", depthshade=False, label="seeds")

        # arrows for [100],[010],[001] from each seed using orientation matrices
        # arrow length scaled to box size
        arrow_len = 0.08 * float(np.max(dims))
        have_R = hasattr(self, "_grain_orientations") and (self._grain_orientations is not None) \
                and (int(np.shape(self._grain_orientations)[0]) == G)
        I3 = np.eye(3, dtype=np.float32)

        for gid in range(G):
            p = seeds_np[gid]
            Rg = np.asarray(self._grain_orientations[gid], dtype=np.float32).reshape(3, 3) if have_R else I3

            # Sample-frame directions for crystal axes
            d100 = (Rg @ np.array([1.0, 0.0, 0.0], dtype=np.float32))
            d010 = (Rg @ np.array([0.0, 1.0, 0.0], dtype=np.float32))
            d001 = (Rg @ np.array([0.0, 0.0, 1.0], dtype=np.float32))

            ax.quiver(float(p[0]), float(p[1]), float(p[2]),
                    float(d100[0]), float(d100[1]), float(d100[2]),
                    length=arrow_len, normalize=True, color="r", linewidth=1.0)
            ax.quiver(float(p[0]), float(p[1]), float(p[2]),
                    float(d010[0]), float(d010[1]), float(d010[2]),
                    length=arrow_len, normalize=True, color="g", linewidth=1.0)
            ax.quiver(float(p[0]), float(p[1]), float(p[2]),
                    float(d001[0]), float(d001[1]), float(d001[2]),
                    length=arrow_len, normalize=True, color="b", linewidth=1.0)

        def _euler_zyx_from_R(R):
            r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
            r10, r11, r12 = R[1, 0], R[1, 1], R[1, 2]
            r20, r21, r22 = R[2, 0], R[2, 1], R[2, 2]
            pitch = np.arcsin(np.clip(-r20, -1.0, 1.0))
            cpitch = np.cos(pitch)
            if abs(cpitch) > 1e-7:
                roll = np.arctan2(r21, r22)
                yaw = np.arctan2(r10, r00)
            else:
                roll = 0.0
                yaw = np.arctan2(-r01, r11)
            return yaw, pitch, roll

        if label_orientations and (G < 10):
            handles = []
            labels_out = []

            for gid in range(G):
                p = seeds_np[gid]

                # in-plot numeric label (1-based)
                ax.text(float(p[0]), float(p[1]), float(p[2] + 0.02 * dims[2]),
                        f"{gid + 1}", fontsize=9, color="k", ha="center", va="bottom")

                # legend line with Euler angles
                Rg = np.asarray(self._grain_orientations[gid], dtype=np.float64).reshape(3, 3) if have_R else np.eye(3, dtype=np.float64)
                yaw, pitch, roll = _euler_zyx_from_R(Rg)
                yd = float(np.degrees(yaw))
                pd = float(np.degrees(pitch))
                rd = float(np.degrees(roll))
                grain_color = _color_for_gid(gid)
                handle = mpatches.Patch(facecolor=grain_color, edgecolor="k", linewidth=0.5)
                label_txt = f"{gid + 1}: yaw={yd:.1f}, pitch={pd:.1f}, roll={rd:.1f}"
                handles.append(handle)
                labels_out.append(label_txt)

            # park the legend outside on the right; reserve space
            plt.tight_layout(rect=[0.0, 0.0, 0.5, 1.0])
            ax.legend(handles=handles, labels=labels_out,
                    loc="center left", bbox_to_anchor=(1.15, 0.5),
                    frameon=True, title="Grain orientation (deg)", fontsize=8)
        else:
            plt.tight_layout()
        
        return fig, ax
    # -------------------------------------
    
    ## Properties
    @property
    def dimensions(self):
        """
        Return the dimensions array (length 3).
        """
        if self._dimensions is None:
            print("self._dimensions has not been initialized yet")
        return self._dimensions

    @property
    def offset(self):
        """
        Return the offset array (length 3).
        """
        if self._offset is None:
            print("self._offset has not been initialized yet")
        return self._offset
    
    @property
    def rotation(self):
        """
        Return the rotation matrix (3x3).
        """
        if self._rotation is None:
            print("self._rotation has not been initialized yet")
        return self._rotation

    @property
    def chunk_volume(self):
        """
        Return the chunk volume.
        """
        if self._chunk_volume is None:
            print("self._chunk_volume has not been initialized yet")
        return self._chunk_volume

    @property
    def matrix(self):
        """
        Return the sample matrix (3x3).
        """
        if self._matrix is None:
            self._matrix = np.diag(self.dimensions)
        return self._matrix

    @property
    def corners(self):
        """
        Return the corners of the sample parallelepiped (8x3).
        """
        if self._corners is None:
            self._corners = (self.get_unit_corners() @ self.matrix) - (self.dimensions * 0.5) + self.offset
        return self._corners
    
    @property
    def chunk_positions(self):
        """
        Return the array of chunk positions (Nx3).
        """
        if self._chunk_positions is None:
            print("self._chunk_positions has not been initialized yet")
        return self._chunk_positions
    
    @property
    def chunk_dimensions(self):
        """
        Return the chunk dimensions (in lattice units).
        """
        if self._chunk_dimensions is None:
            print("self._chunk_dimensions has not been initialized yet")
        return self._chunk_dimensions
    
    @property
    def chunk_total(self):
        """
        Return the total number of chunks in the sample.
        """
        if self._chunk_total is None:
            print("self._chunk_total has not been initialized yet")
        return self._chunk_total

    @property
    def sample_type(self):
        """
        Return the current sample type: 'single' or 'poly'.
        """
        if not hasattr(self, "_sample_type"):
            self._sample_type = "single"
        return self._sample_type

    @property
    def streaming_mode(self):
        """
        Return True if streaming mode is enabled.

        In streaming mode, chunks are generated on-demand during simulation
        rather than being loaded from disk files; generated on the GPU, they
        are handed over in device memory with their species as codes.
        """
        return getattr(self, "_streaming_mode", False)