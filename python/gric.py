"""
GRIC Python Native Library Interface.

Provides fast, zero-copy, in-memory clustering using the native libgric C engine.
Supports both single-frame real-time streaming and scikit-learn style batch processing.
"""

import ctypes
import ctypes.util
import glob
import os
import sys
from typing import Optional, Union, Tuple, List
import numpy as np


def _platform_lib_names() -> List[str]:
    if sys.platform == "darwin":
        return ["libgric.dylib", "libgric.so", "gric.dll"]
    if sys.platform == "win32":
        return ["gric.dll", "libgric.dll", "libgric.so"]
    return ["libgric.so", "libgric.dylib", "gric.dll"]


def _find_libgric() -> str:
    """Locate the compiled libgric shared library."""
    lib_names = _platform_lib_names()

    env_path = os.environ.get("LIBGRIC_PATH")
    if env_path:
        if os.path.isfile(env_path):
            return os.path.abspath(env_path)
        if os.path.isdir(env_path):
            for name in lib_names:
                candidate = os.path.join(env_path, name)
                if os.path.isfile(candidate):
                    return os.path.abspath(candidate)
        return env_path

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(pkg_dir, ".."))

    search_dirs = [os.path.join(repo_root, "build")]
    for bdir in sorted(glob.glob(os.path.join(repo_root, "build*"))):
        if os.path.isdir(bdir) and bdir not in search_dirs:
            search_dirs.append(bdir)
    search_dirs.extend([pkg_dir, repo_root])

    for directory in search_dirs:
        for name in lib_names:
            for rel in (name, os.path.join("Release", name), os.path.join("Debug", name)):
                candidate = os.path.join(directory, rel)
                if os.path.isfile(candidate):
                    return os.path.abspath(candidate)

    found = ctypes.util.find_library("gric")
    if found:
        return found

    return lib_names[0]


class _GricClusterConfig(ctypes.Structure):
    _fields_ = [
        ("rlim", ctypes.c_double),
        ("maxnbclust", ctypes.c_int),
        ("maxnbfr", ctypes.c_long),
        ("tm_mixing_coeff", ctypes.c_double),
        ("use_double", ctypes.c_int),
        ("use_sq16", ctypes.c_int),
        ("use_eq16", ctypes.c_int),
        ("te4_mode", ctypes.c_int),
        ("te5_mode", ctypes.c_int),
        ("entropy_mode", ctypes.c_int),
        ("entropy_gate_bits", ctypes.c_double),
        ("pred_mode", ctypes.c_int),
        ("gprob_mode", ctypes.c_int),
        ("soft_bayesian_mode", ctypes.c_int),
        ("sparse_dcc_mode", ctypes.c_int),
        ("sparse_dcc_extra_evals", ctypes.c_int),
        ("maxcl_strategy", ctypes.c_int),
        ("discard_fraction", ctypes.c_double),
        ("query_mode", ctypes.c_int),
        ("ncpu", ctypes.c_int),
    ]


class _LibGric:
    _instance = None

    def __init__(self, lib_path: Optional[str] = None):
        if lib_path is None:
            lib_path = _find_libgric()
        self.lib_path = lib_path
        self.lib = ctypes.CDLL(lib_path)

        # Function signatures
        self.lib.gric_version.restype = ctypes.c_char_p
        self.lib.gric_version.argtypes = []

        self.lib.gric_cluster_config_default.restype = ctypes.c_int
        self.lib.gric_cluster_config_default.argtypes = [ctypes.POINTER(_GricClusterConfig)]

        self.lib.gric_cluster_create.restype = ctypes.c_void_p
        self.lib.gric_cluster_create.argtypes = [
            ctypes.POINTER(_GricClusterConfig),
            ctypes.c_size_t,
        ]

        self.lib.gric_cluster_create_simple.restype = ctypes.c_void_p
        self.lib.gric_cluster_create_simple.argtypes = [ctypes.c_size_t, ctypes.c_double]

        self.lib.gric_cluster_feed_frame.restype = ctypes.c_int
        self.lib.gric_cluster_feed_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
        ]

        self.lib.gric_cluster_feed_frame_f32.restype = ctypes.c_int
        self.lib.gric_cluster_feed_frame_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]

        self.lib.gric_cluster_feed_batch.restype = ctypes.c_int
        self.lib.gric_cluster_feed_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
        ]

        self.lib.gric_cluster_feed_batch_f32.restype = ctypes.c_int
        self.lib.gric_cluster_feed_batch_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
        ]

        self.lib.gric_cluster_get_num_clusters.restype = ctypes.c_int64
        self.lib.gric_cluster_get_num_clusters.argtypes = [ctypes.c_void_p]

        self.lib.gric_cluster_get_anchors.restype = ctypes.c_int64
        self.lib.gric_cluster_get_anchors.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_size_t,
        ]

        self.lib.gric_cluster_get_dcc.restype = ctypes.c_int
        self.lib.gric_cluster_get_dcc.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]

        self.lib.gric_cluster_reset.restype = ctypes.c_int
        self.lib.gric_cluster_reset.argtypes = [ctypes.c_void_p]

        self.lib.gric_cluster_set_query_mode.restype = ctypes.c_int
        self.lib.gric_cluster_set_query_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]

        self.lib.gric_cluster_load_anchors.restype = ctypes.c_int64
        self.lib.gric_cluster_load_anchors.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        self.lib.gric_cluster_get_last_dist.restype = ctypes.c_double
        self.lib.gric_cluster_get_last_dist.argtypes = [ctypes.c_void_p]

        self.lib.gric_cluster_destroy.restype = None
        self.lib.gric_cluster_destroy.argtypes = [ctypes.c_void_p]

    @classmethod
    def get(cls, lib_path: Optional[str] = None) -> "_LibGric":
        if lib_path is not None:
            resolved = os.path.abspath(lib_path) if os.path.exists(lib_path) else lib_path
            if cls._instance is not None and cls._instance.lib_path == resolved:
                return cls._instance
            inst = cls(resolved)
            if cls._instance is None:
                cls._instance = inst
            return inst
        if cls._instance is None:
            cls._instance = cls(None)
        return cls._instance


def version() -> str:
    """Return the GRIC C library version string."""
    return _LibGric.get().lib.gric_version().decode("utf-8")


class Clusterer:
    """
    High-performance clustering engine backed by native libgric.

    Parameters
    ----------
    ndim : int
        Dimensionality of input coordinate vectors.
    rlim : float, default=0.5
        Clustering radius threshold.
    max_clusters : int, default=256
        Maximum cluster capacity. Set to 0 for unlimited dynamic capacity.
    use_sq16 : bool, default=False
        Enable 16-bit scalar quantization pruning.
    use_eq16 : bool, default=False
        Enable 16-bit E8 lattice quantization pruning.
    te4_mode : bool, default=True
        Enable 4-point triangle inequality pruning.
    entropy_mode : bool, default=False
        Enable entropy-guided target search.
    ncpu : int, default=1
        Number of worker threads.
    lib_path : str, optional
        Path to custom libgric.so.
    """

    def __init__(
        self,
        ndim: int,
        rlim: float = 0.5,
        max_clusters: int = 256,
        use_sq16: bool = False,
        use_eq16: bool = False,
        te4_mode: bool = True,
        entropy_mode: bool = False,
        query_mode: bool = False,
        ncpu: int = 1,
        lib_path: Optional[str] = None,
    ):
        if ndim <= 0:
            raise ValueError(f"ndim must be positive, got {ndim}")

        self._ndim = int(ndim)
        self._gric = _LibGric.get(lib_path)

        cfg = _GricClusterConfig()
        self._gric.lib.gric_cluster_config_default(ctypes.byref(cfg))
        cfg.rlim = float(rlim)
        cfg.maxnbclust = int(max_clusters)
        cfg.use_sq16 = 1 if use_sq16 else 0
        cfg.use_eq16 = 1 if use_eq16 else 0
        cfg.te4_mode = 1 if te4_mode else 0
        cfg.entropy_mode = 1 if entropy_mode else 0
        cfg.query_mode = 1 if query_mode else 0
        cfg.ncpu = int(ncpu)

        self._handle = self._gric.lib.gric_cluster_create(ctypes.byref(cfg), self._ndim)
        if not self._handle:
            raise MemoryError("Failed to allocate native GRIC clusterer context")

    def __del__(self):
        self.close()

    def close(self):
        """Release all native C memory allocations."""
        if hasattr(self, "_handle") and self._handle:
            self._gric.lib.gric_cluster_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @property
    def ndim(self) -> int:
        """Dimensionality of the feature vector space."""
        return self._ndim

    @property
    def num_clusters(self) -> int:
        """Number of clusters currently discovered."""
        self._check_alive()
        return int(self._gric.lib.gric_cluster_get_num_clusters(self._handle))

    def feed(self, frame: Union[np.ndarray, List[float]]) -> int:
        """
        Process a single incoming frame in real-time.

        Parameters
        ----------
        frame : array-like of shape (ndim,)
            Coordinate vector of incoming sample (zero-copy for C-contiguous float32/float64).

        Returns
        -------
        int
            Assigned cluster ID.
        """
        self._check_alive()
        out_cid = ctypes.c_int64(-1)

        if isinstance(frame, np.ndarray) and frame.dtype == np.float32:
            arr = (
                frame
                if frame.flags.c_contiguous
                else np.ascontiguousarray(frame, dtype=np.float32)
            )
            if arr.size != self._ndim:
                raise ValueError(f"Expected frame with {self._ndim} dimensions, got {arr.size}")
            data_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            status = self._gric.lib.gric_cluster_feed_frame_f32(
                self._handle, data_ptr, ctypes.byref(out_cid)
            )
            if status != 0:
                raise RuntimeError(
                    f"gric_cluster_feed_frame_f32 failed with status code {status}"
                )
            return int(out_cid.value)

        if isinstance(frame, np.ndarray) and frame.dtype == np.float64 and frame.flags.c_contiguous:
            arr = frame
        else:
            arr = np.ascontiguousarray(frame, dtype=np.float64)
        if arr.size != self._ndim:
            raise ValueError(f"Expected frame with {self._ndim} dimensions, got {arr.size}")

        data_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        status = self._gric.lib.gric_cluster_feed_frame(
            self._handle, data_ptr, ctypes.byref(out_cid)
        )
        if status != 0:
            raise RuntimeError(f"gric_cluster_feed_frame failed with status code {status}")
        return int(out_cid.value)

    def feed_batch(self, X: np.ndarray) -> np.ndarray:
        """
        Process a 2D batch of frames with zero-copy buffer passing.

        Parameters
        ----------
        X : array-like of shape (n_samples, ndim)
            2D matrix of input samples (zero-copy for C-contiguous float32/float64).

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Assigned cluster indices.
        """
        self._check_alive()
        if isinstance(X, np.ndarray) and X.dtype == np.float32:
            X_arr = (
                X
                if (X.ndim == 2 and X.flags.c_contiguous)
                else np.ascontiguousarray(X, dtype=np.float32)
            )
            if X_arr.ndim != 2 or X_arr.shape[1] != self._ndim:
                raise ValueError(
                    f"Expected 2D array of shape (N, {self._ndim}), got {X_arr.shape}"
                )
            num_frames = X_arr.shape[0]
            out_labels = np.empty(num_frames, dtype=np.int64)
            if num_frames == 0:
                return out_labels
            data_ptr = X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            out_ptr = out_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            status = self._gric.lib.gric_cluster_feed_batch_f32(
                self._handle, data_ptr, num_frames, out_ptr
            )
            if status != 0:
                raise RuntimeError(
                    f"gric_cluster_feed_batch_f32 failed with status code {status}"
                )
            return out_labels

        if (
            isinstance(X, np.ndarray)
            and X.dtype == np.float64
            and X.ndim == 2
            and X.flags.c_contiguous
        ):
            X_arr = X
        else:
            X_arr = np.ascontiguousarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self._ndim:
            raise ValueError(f"Expected 2D array of shape (N, {self._ndim}), got {X_arr.shape}")

        num_frames = X_arr.shape[0]
        out_labels = np.empty(num_frames, dtype=np.int64)
        if num_frames == 0:
            return out_labels

        data_ptr = X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        out_ptr = out_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

        status = self._gric.lib.gric_cluster_feed_batch(self._handle, data_ptr, num_frames, out_ptr)
        if status != 0:
            raise RuntimeError(f"gric_cluster_feed_batch failed with status code {status}")
        return out_labels

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Scikit-learn compatible alias for feed_batch.

        Parameters
        ----------
        X : array-like of shape (n_samples, ndim)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        return self.feed_batch(X)

    @property
    def anchors(self) -> np.ndarray:
        """
        Array of shape (K, ndim) containing all discovered cluster centroids.
        """
        self._check_alive()
        K = self.num_clusters
        if K == 0:
            return np.empty((0, self._ndim), dtype=np.float64)

        coords = np.empty((K, self._ndim), dtype=np.float64)
        coords_ptr = coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        n_exported = self._gric.lib.gric_cluster_get_anchors(
            self._handle, coords_ptr, None, K
        )
        if n_exported < 0:
            raise RuntimeError("Failed to export cluster anchors")
        return coords[:n_exported]

    @property
    def member_counts(self) -> np.ndarray:
        """
        Array of shape (K,) containing member count per cluster.
        """
        self._check_alive()
        K = self.num_clusters
        if K == 0:
            return np.empty(0, dtype=np.int32)

        members = np.empty(K, dtype=np.int32)
        members_ptr = members.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

        n_exported = self._gric.lib.gric_cluster_get_anchors(
            self._handle, None, members_ptr, K
        )
        if n_exported < 0:
            coords = np.empty((K, self._ndim), dtype=np.float64)
            coords_ptr = coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            n_exported = self._gric.lib.gric_cluster_get_anchors(
                self._handle, coords_ptr, members_ptr, K
            )
        if n_exported < 0:
            raise RuntimeError("Failed to export cluster member counts")
        return members[:n_exported]

    @property
    def dcc(self) -> np.ndarray:
        """
        Distance-between-cluster-centers (DCC) square matrix of shape (K, K).
        """
        self._check_alive()
        K = self.num_clusters
        if K == 0:
            return np.empty((0, 0), dtype=np.float64)

        dcc_matrix = np.empty((K, K), dtype=np.float64)
        dcc_ptr = dcc_matrix.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        status = self._gric.lib.gric_cluster_get_dcc(self._handle, dcc_ptr, K)
        if status != 0:
            raise RuntimeError("Failed to export DCC matrix")
        return dcc_matrix

    def reset(self):
        """Reset internal clustering state while retaining memory buffers."""
        self._check_alive()
        status = self._gric.lib.gric_cluster_reset(self._handle)
        if status != 0:
            raise RuntimeError("Failed to reset clusterer")

    def set_query_mode(self, enabled: bool = True):
        """Enable or disable query/classification mode."""
        self._check_alive()
        status = self._gric.lib.gric_cluster_set_query_mode(self._handle, 1 if enabled else 0)
        if status != 0:
            raise RuntimeError(f"gric_cluster_set_query_mode failed with status code {status}")

    def load_anchors(self, file_path: str) -> int:
        """Load pre-computed cluster anchors from a binary (.bin) or ASCII file.

        Returns
        -------
        int
            Number of anchors loaded.
        """
        self._check_alive()
        n_loaded = self._gric.lib.gric_cluster_load_anchors(
            self._handle, file_path.encode("utf-8")
        )
        if n_loaded < 0:
            raise RuntimeError(f"gric_cluster_load_anchors failed with status code {n_loaded}")
        return int(n_loaded)

    @property
    def last_dist(self) -> float:
        """Distance between the most recently fed sample and its assigned anchor."""
        self._check_alive()
        return float(self._gric.lib.gric_cluster_get_last_dist(self._handle))

    def _check_alive(self):
        if not hasattr(self, "_handle") or not self._handle:
            raise RuntimeError("Clusterer session has been closed or was not initialized")
