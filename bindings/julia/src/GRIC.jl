module GRIC

using Libdl

export Clusterer, feed!, feed_batch!, anchors, member_counts, num_clusters, version

const libgric = "libgric"

function __init__()
    # Priority 1: User-specified explicit path to library or its parent directory
    if haskey(ENV, "LIBGRIC_PATH")
        p = ENV["LIBGRIC_PATH"]
        dir = isfile(p) ? dirname(p) : p
        if isdir(dir) && !(dir in Libdl.DL_LOAD_PATH)
            pushfirst!(Libdl.DL_LOAD_PATH, dir)
        end
    end

    # Priority 2: Common build directories relative to package source
    pkg_dir = normpath(joinpath(@__DIR__, "..", "..", ".."))
    for candidate in [
        joinpath(pkg_dir, "build"),
        joinpath(pkg_dir, "build-asan"),
        joinpath(pkg_dir, "build-milk"),
        pkg_dir
    ]
        if isdir(candidate) && !(candidate in Libdl.DL_LOAD_PATH)
            pushfirst!(Libdl.DL_LOAD_PATH, candidate)
        end
    end
end

"""
    version() -> String

Retrieve the version string of the compiled GRIC C library.
"""
function version()::String
    ptr = ccall((:gric_version, libgric), Cstring, ())
    return unsafe_string(ptr)
end

struct GricClusterConfig
    rlim::Cdouble
    maxnbclust::Cint
    maxnbfr::Clong
    tm_mixing_coeff::Cdouble
    use_double::Cint
    use_sq16::Cint
    use_eq16::Cint
    te4_mode::Cint
    te5_mode::Cint
    entropy_mode::Cint
    entropy_gate_bits::Cdouble
    pred_mode::Cint
    gprob_mode::Cint
    soft_bayesian_mode::Cint
    sparse_dcc_mode::Cint
    sparse_dcc_extra_evals::Cint
    maxcl_strategy::Cint
    discard_fraction::Cdouble
    query_mode::Cint
    ncpu::Cint
end

"""
    Clusterer(ndim; rlim=0.5, max_clusters=0)
    Clusterer(ndim, radius; max_clusters=0)

Instantiate a high-performance in-memory GRIC clustering session.
Memory is automatically released when the Julia object is garbage-collected.
"""
mutable struct Clusterer
    handle::Ptr{Cvoid}
    ndim::Int

    function Clusterer(ndim::Integer; rlim::Real = 0.5, max_clusters::Integer = 0)
        ndim > 0 || throw(ArgumentError("ndim must be positive"))
        max_clusters >= 0 || throw(ArgumentError("max_clusters must be >= 0"))

        h = if max_clusters == 0
            ccall((:gric_cluster_create_simple, libgric),
                  Ptr{Cvoid}, (Csize_t, Cdouble), Csize_t(ndim), Cdouble(rlim))
        else
            cfg_ref = Ref{GricClusterConfig}()
            st = ccall((:gric_cluster_config_default, libgric),
                       Cint, (Ptr{GricClusterConfig},), cfg_ref)
            st == 0 || error("gric_cluster_config_default failed with status code $st")
            d = cfg_ref[]
            cfg = GricClusterConfig(
                Cdouble(rlim),
                Cint(max_clusters),
                d.maxnbfr,
                d.tm_mixing_coeff,
                d.use_double,
                d.use_sq16,
                d.use_eq16,
                d.te4_mode,
                d.te5_mode,
                d.entropy_mode,
                d.entropy_gate_bits,
                d.pred_mode,
                d.gprob_mode,
                d.soft_bayesian_mode,
                d.sparse_dcc_mode,
                d.sparse_dcc_extra_evals,
                d.maxcl_strategy,
                d.discard_fraction,
                d.query_mode,
                d.ncpu,
            )
            ccall((:gric_cluster_create, libgric),
                  Ptr{Cvoid}, (Ref{GricClusterConfig}, Csize_t),
                  Ref(cfg), Csize_t(ndim))
        end
        h != C_NULL || error("Failed to allocate GRIC clustering session")

        obj = new(h, Int(ndim))
        finalizer(obj) do c
            if c.handle != C_NULL
                ccall((:gric_cluster_destroy, libgric), Cvoid, (Ptr{Cvoid},), c.handle)
                c.handle = C_NULL
            end
        end
        return obj
    end
end

Clusterer(ndim::Integer, radius::Real; max_clusters::Integer = 0) =
    Clusterer(ndim; rlim = radius, max_clusters = max_clusters)

"""
    feed!(c::Clusterer, frame::AbstractVector{<:Real}) -> Int64

Feed a single incoming coordinate frame into the clusterer.
Contiguous `Float64` and `Float32` vectors/views (`stride(frame, 1) == 1`) are passed zero-copy.
Returns the assigned cluster index (>= 0).
"""
function feed!(c::Clusterer, frame::StridedVector{Float64})::Int64
    if length(frame) != c.ndim
        throw(DimensionMismatch("Expected vector of length $(c.ndim), got $(length(frame))"))
    end
    buf = stride(frame, 1) == 1 ? frame : Vector{Float64}(frame)
    out_cid = Ref{Int64}(-1)
    status = GC.@preserve c buf out_cid begin
        c.handle != C_NULL || error("Clusterer handle is closed")
        ccall((:gric_cluster_feed_frame, libgric),
              Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Int64}),
              c.handle, pointer(buf), out_cid)
    end
    status == 0 || error("gric_cluster_feed_frame failed with status code $status")
    return out_cid[]
end

function feed!(c::Clusterer, frame::StridedVector{Float32})::Int64
    if length(frame) != c.ndim
        throw(DimensionMismatch("Expected vector of length $(c.ndim), got $(length(frame))"))
    end
    buf = stride(frame, 1) == 1 ? frame : Vector{Float32}(frame)
    out_cid = Ref{Int64}(-1)
    status = GC.@preserve c buf out_cid begin
        c.handle != C_NULL || error("Clusterer handle is closed")
        ccall((:gric_cluster_feed_frame_f32, libgric),
              Cint, (Ptr{Cvoid}, Ptr{Cfloat}, Ptr{Int64}),
              c.handle, pointer(buf), out_cid)
    end
    status == 0 || error("gric_cluster_feed_frame_f32 failed with status code $status")
    return out_cid[]
end

function feed!(c::Clusterer, frame::AbstractVector{<:Real})::Int64
    if length(frame) != c.ndim
        throw(DimensionMismatch("Expected vector of length $(c.ndim), got $(length(frame))"))
    end
    return feed!(c, Float64.(frame))
end

"""
    feed_batch!(c::Clusterer, X::AbstractMatrix{<:Real}) -> Vector{Int64}

Process a batch of frames (shape: n_samples × ndim).
Returns a vector of assigned cluster indices.
"""
function feed_batch!(c::Clusterer, flat::StridedVector{Float64}, num_frames::Integer)::Vector{Int64}
    num_frames >= 0 || throw(ArgumentError("num_frames must be >= 0"))
    expected = Int(num_frames) * c.ndim
    length(flat) == expected ||
        throw(DimensionMismatch("Expected flat vector of length $expected, got $(length(flat))"))
    num_frames == 0 && return Int64[]

    buf = stride(flat, 1) == 1 ? flat : Vector{Float64}(flat)
    out_ids = Vector{Int64}(undef, num_frames)
    status = GC.@preserve c buf out_ids begin
        c.handle != C_NULL || error("Clusterer handle is closed")
        ccall((:gric_cluster_feed_batch, libgric),
              Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Int64}),
              c.handle, pointer(buf), Csize_t(num_frames), pointer(out_ids))
    end
    status == 0 || error("gric_cluster_feed_batch failed with status code $status")
    return out_ids
end

function feed_batch!(c::Clusterer, flat::StridedVector{Float32}, num_frames::Integer)::Vector{Int64}
    num_frames >= 0 || throw(ArgumentError("num_frames must be >= 0"))
    expected = Int(num_frames) * c.ndim
    length(flat) == expected ||
        throw(DimensionMismatch("Expected flat vector of length $expected, got $(length(flat))"))
    num_frames == 0 && return Int64[]

    buf = stride(flat, 1) == 1 ? flat : Vector{Float32}(flat)
    out_ids = Vector{Int64}(undef, num_frames)
    status = GC.@preserve c buf out_ids begin
        c.handle != C_NULL || error("Clusterer handle is closed")
        ccall((:gric_cluster_feed_batch_f32, libgric),
              Cint, (Ptr{Cvoid}, Ptr{Cfloat}, Csize_t, Ptr{Int64}),
              c.handle, pointer(buf), Csize_t(num_frames), pointer(out_ids))
    end
    status == 0 || error("gric_cluster_feed_batch_f32 failed with status code $status")
    return out_ids
end

function feed_batch!(c::Clusterer, X::AbstractMatrix{Float32})::Vector{Int64}
    if size(X, 2) != c.ndim
        throw(DimensionMismatch("Expected matrix with $(c.ndim) columns, got $(size(X, 2))"))
    end
    num_frames = size(X, 1)
    num_frames == 0 && return Int64[]

    if X isa StridedMatrix{Float32} && stride(X, 2) == 1 && stride(X, 1) == c.ndim
        out_ids = Vector{Int64}(undef, num_frames)
        status = GC.@preserve c X out_ids begin
            c.handle != C_NULL || error("Clusterer handle is closed")
            ccall((:gric_cluster_feed_batch_f32, libgric),
                  Cint, (Ptr{Cvoid}, Ptr{Cfloat}, Csize_t, Ptr{Int64}),
                  c.handle, pointer(X), Csize_t(num_frames), pointer(out_ids))
        end
        status == 0 || error("gric_cluster_feed_batch_f32 failed with status code $status")
        return out_ids
    end

    flat_coords = Vector{Float32}(undef, num_frames * c.ndim)
    @inbounds for i in 1:num_frames
        base = (i - 1) * c.ndim
        for d in 1:c.ndim
            flat_coords[base + d] = X[i, d]
        end
    end
    return feed_batch!(c, flat_coords, num_frames)
end

function feed_batch!(c::Clusterer, X::AbstractMatrix{<:Real})::Vector{Int64}
    if size(X, 2) != c.ndim
        throw(DimensionMismatch("Expected matrix with $(c.ndim) columns, got $(size(X, 2))"))
    end
    num_frames = size(X, 1)
    num_frames == 0 && return Int64[]

    if X isa StridedMatrix{Float64} && stride(X, 2) == 1 && stride(X, 1) == c.ndim
        out_ids = Vector{Int64}(undef, num_frames)
        status = GC.@preserve c X out_ids begin
            c.handle != C_NULL || error("Clusterer handle is closed")
            ccall((:gric_cluster_feed_batch, libgric),
                  Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Csize_t, Ptr{Int64}),
                  c.handle, pointer(X), Csize_t(num_frames), pointer(out_ids))
        end
        status == 0 || error("gric_cluster_feed_batch failed with status code $status")
        return out_ids
    end

    flat_coords = Vector{Float64}(undef, num_frames * c.ndim)
    @inbounds for i in 1:num_frames
        base = (i - 1) * c.ndim
        for d in 1:c.ndim
            flat_coords[base + d] = Float64(X[i, d])
        end
    end
    return feed_batch!(c, flat_coords, num_frames)
end

feed!(c::Clusterer, X::AbstractMatrix{<:Real}) = feed_batch!(c, X)

"""
    num_clusters(c::Clusterer) -> Int

Query current number of active clusters discovered.
"""
function num_clusters(c::Clusterer)::Int
    k = GC.@preserve c begin
        c.handle == C_NULL ? Int64(0) :
            ccall((:gric_cluster_get_num_clusters, libgric), Int64, (Ptr{Cvoid},), c.handle)
    end
    return max(0, Int(k))
end

"""
    anchors(c::Clusterer) -> Matrix{Float64}

Retrieve all discovered cluster centroids (matrix of size K × ndim).
"""
function anchors(c::Clusterer)::Matrix{Float64}
    K = num_clusters(c)
    K == 0 && return Matrix{Float64}(undef, 0, c.ndim)

    flat = Vector{Float64}(undef, K * c.ndim)
    n = GC.@preserve c flat begin
        c.handle != C_NULL || error("Clusterer handle is closed")
        ccall((:gric_cluster_get_anchors, libgric),
              Int64, (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cint}, Csize_t),
              c.handle, pointer(flat), C_NULL, Csize_t(K))
    end
    n > 0 || return Matrix{Float64}(undef, 0, c.ndim)

    out = Matrix{Float64}(undef, Int(n), c.ndim)
    @inbounds for i in 1:Int(n)
        base = (i - 1) * c.ndim
        for d in 1:c.ndim
            out[i, d] = flat[base + d]
        end
    end
    return out
end

"""
    member_counts(c::Clusterer) -> Vector{Int32}

Retrieve per-cluster member counts without copying anchor coordinates.
"""
function member_counts(c::Clusterer)::Vector{Int32}
    K = num_clusters(c)
    K == 0 && return Int32[]

    counts = Vector{Cint}(undef, K)
    n = GC.@preserve c counts begin
        c.handle != C_NULL || error("Clusterer handle is closed")
        ccall((:gric_cluster_get_anchors, libgric),
              Int64, (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cint}, Csize_t),
              c.handle, C_NULL, pointer(counts), Csize_t(K))
    end
    if n < 0
        tmp = Vector{Float64}(undef, K * c.ndim)
        n = GC.@preserve c counts tmp begin
            ccall((:gric_cluster_get_anchors, libgric),
                  Int64, (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cint}, Csize_t),
                  c.handle, pointer(tmp), pointer(counts), Csize_t(K))
        end
    end
    n > 0 || return Int32[]
    resize!(counts, Int(n))
    return Int32.(counts)
end

end # module
