"""

	hierarchicle_lengthscale_estimate(x::Vector{Float64}, w::Vector{Float64})

**Topological Tree Build**: Tracks agglomerative single-linkage merges to find the true macro-valley 
   "elbow jump", defining a data-driven bandwidth scaling factor.
"""
function hierarchicle_lengthscale_estimate(x::Vector{<:Real}, weights::StatsBase.AbstractWeights=uweights(length(x)); sorted=false)
    # --- PHASE 1: TREE-DRIVEN BANDWIDTH ---
	n = length(x)
	xs,ws = if !sorted
		p = sortperm(x)
		x[p], weights[p] / sum(weights)
	else
		x, weights
	end
    
    # Store absolute boundaries
    true_min = xs[1]
    true_max = xs[end]
    global_span = true_max - true_min
    
    active_intervals = [[xs[i], xs[i]] for i in 1:n]
    merge_gaps = Float64[]
    
    while length(active_intervals) > 1
        min_gap = Inf
        merge_idx = -1
        for i in 1:(length(active_intervals) - 1)
            gap = active_intervals[i+1][1] - active_intervals[i][2]
            if gap < min_gap
                min_gap = gap
                merge_idx = i
            end
        end
        push!(merge_gaps, min_gap)
        active_intervals[merge_idx][2] = active_intervals[merge_idx + 1][2]
        deleteat!(active_intervals, merge_idx + 1)
    end
    
    return _elbow_lengthscale(merge_gaps, n, global_span)
end

# Elbow-jump selection on the ascending single-linkage merge gaps, clamped to [span/√n, span/5].
# Only gaps up to the `tail_quantile` fraction of the sorted gaps are searched for the jump.
function _elbow_lengthscale(merge_gaps::Vector{Float64}, n::Int, global_span::Real; tail_quantile::Real=1.0)
    start_look = floor(Int, length(merge_gaps) * 0.5)
    stop_look = max(start_look + 1, floor(Int, length(merge_gaps) * tail_quantile))
    max_jump = -1.0
    critical_idx = start_look
    for i in start_look:(stop_look - 1)
        jump = merge_gaps[i+1] / max(1e-9, merge_gaps[i])
        if jump > max_jump
            max_jump = jump
            critical_idx = i
        end
    end

    tree_lengthscale = 2merge_gaps[critical_idx]
    # Safe bounds
    return clamp(tree_lengthscale, global_span / sqrt(n), global_span / 5.0)
end

"""
    hierarchicle_lengthscale_estimate(X::AbstractMatrix, weights)

N-dimensional version for a `d×n` sample matrix. Single-linkage merge gaps are the sorted edge lengths of the
Euclidean minimum spanning tree, computed on axes rescaled to unit range; the elbow jump gives a scalar
bandwidth in those units. The elbow is searched only below the 90% quantile of the gaps, and the result is
capped per axis by Scott's rule (`n_eff^(-1/(d+4))` times the weighted standard deviation). Returns the
per-axis bandwidth vector (length `d`). For `d == 1` this is the scalar method (no tail restriction or cap)
wrapped in a vector.
"""
function hierarchicle_lengthscale_estimate(X::AbstractMatrix{<:Real}, weights::StatsBase.AbstractWeights=uweights(size(X, 2)); kwargs...)
    d, n = size(X)
    @assert length(weights) == n "Samples and weights must match."
    d == 1 && return [hierarchicle_lengthscale_estimate(collect(Float64, X[1, :]), weights; kwargs...)]

    lo = vec(minimum(X, dims=2))
    span = vec(maximum(X, dims=2)) .- lo
    @assert all(>(0), span) "Every axis needs a non-zero range."
    Z = Float64.((X .- lo) ./ span)

    # Prim's algorithm on squared distances
    mst = Vector{Float64}(undef, n - 1)
    dist = fill(Inf, n)
    intree = falses(n)
    cur = 1
    intree[1] = true
    for k in 1:n-1
        best, bj = Inf, 0
        @inbounds for j in 1:n
            intree[j] && continue
            s = 0.0
            for a in 1:d
                s += (Z[a, j] - Z[a, cur])^2
            end
            s < dist[j] && (dist[j] = s)
            if dist[j] < best
                best, bj = dist[j], j
            end
        end
        mst[k] = sqrt(best)
        intree[bj] = true
        cur = bj
    end
    # The jump is searched only below the 90% quantile of the gaps: in d>1 the largest MST edges are
    # just the sparse outskirts of the data and no longer separate clusters.
    h = _elbow_lengthscale(sort!(mst), n, 1.0, tail_quantile=0.9)

    # Cap by Scott's rule per axis (weighted sd, effective sample size) so the tree never over-smooths
    w = Float64.(weights) ./ sum(weights)
    neff = 1 / sum(abs2, w)
    mu = X * w
    sd = sqrt.(max.(vec(sum(w' .* (X .- mu) .^ 2, dims=2)), 0.0))
    scott = neff^(-1 / (d + 4)) .* sd
    return min.(h .* span, scott)
end
