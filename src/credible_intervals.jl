"""
    calculate_spi(data, weights, mass)

Calculates the width and boundaries of the Shortest Probability Interval (SPI)—
the narrowest single continuous interval containing a given `mass` of the total weight.
Returns a NamedTuple with the width, start coordinate, and end coordinate.
"""
function calculate_spi(data::AbstractVector{<:Real}, weights::StatsBase.AbstractWeights, mass::Real)
    @assert length(data) == length(weights) "Data and weights must match in length."
    @assert 0.0 < mass < 1.0 "Mass must be a fraction between 0 and 1."
    
    # 1. Sort data and weights together by data value
    p = sortperm(data)
    X = data[p]
    W = weights[p]
    
    # 2. Compute cumulative weights and target mass
    cum_W = cumsum(W)
    total_W = cum_W[end]
    target_mass = mass * total_W
    
    min_width = Inf
    best_start = X[1]
    best_end = X[end]
    
    n = length(X)
    right_idx = 1
    
    # 3. Slide the continuous window across the sorted array
    for left_idx in 1:n
        # Advance the right pointer until the window contains the target mass
        while right_idx <= n && (cum_W[right_idx] - (left_idx > 1 ? cum_W[left_idx-1] : 0.0) < target_mass)
            right_idx += 1
        end
        
        # If the right pointer exceeds bounds, no more continuous segments can hold this mass
        if right_idx > n
            break
        end
        
        # Calculate the physical distance of this continuous window
        current_width = X[right_idx] - X[left_idx]
        
        if current_width < min_width
            min_width = current_width
            best_start = X[left_idx]
            best_end = X[right_idx]
        end
    end
    
    
	return (start=best_start, finish=best_end)
end

calculate_spi(data,mass::Real) = calculate_spi(data,uweights(length(data)),mass)

# Reflected-Gaussian KDE on a regular grid over the data range, normalised to unit area
# under its piecewise-linear interpolant. Returns (grid, pdf, dx).
function _kde_grid(x::AbstractVector{Float64}, weights::StatsBase.AbstractWeights, grid_size::Int)
    @assert length(x) == length(weights) "Samples and weights must match."

	p = sortperm(x)
    xs = x[p]
	ws = Weights(weights[p] / sum(weights))
    
    # Store absolute boundaries
    true_min = xs[1]
    true_max = xs[end]

	bandwidth = hierarchicle_lengthscale_estimate(xs,ws,sorted=true)
    
    # --- PHASE 2: GRID EVALUATION WITH BOUNDARY REFLECTION ---
    # The evaluation grid stays strictly inside the physical data range
    grid = range(true_min, true_max, length=grid_size)
    dx = step(grid)
    
    pdf_eval = zeros(grid_size)
    for i in 1:grid_size
        g = grid[i]
        
        # 1. Original Data Distance
        z_orig = (g .- xs) ./ bandwidth
        dens_orig = ws .* exp.(-0.5 .* z_orig.^2)
        
        # 2. Left Boundary Reflection Mirror Image
        # Distance from grid point to data points reflected across true_min
        x_ref_left = 2.0 * true_min .- xs
        z_left = (g .- x_ref_left) ./ bandwidth
        dens_left = ws .* exp.(-0.5 .* z_left.^2)
        
        # 3. Right Boundary Reflection Mirror Image
        # Distance from grid point to data points reflected across true_max
        x_ref_right = 2.0 * true_max .- xs
        z_right = (g .- x_ref_right) ./ bandwidth
        dens_right = ws .* exp.(-0.5 .* z_right.^2)
        
        # Sum original + reflected densities
        pdf_eval[i] = sum(dens_orig + dens_left + dens_right) / (sqrt(2*π) * bandwidth)
    end
    
    # Normalize the piecewise-linear interpolant to exactly unit area (trapezoid rule)
    pdf_eval ./= dx * (sum(pdf_eval) - 0.5 * (pdf_eval[1] + pdf_eval[end]))
    return grid, pdf_eval, dx
end

"""
    calculate_hpd(x, weights, mass::Float64; grid_size::Int=2048, return_mass::Bool=false)

Calculates macro-clean, non-shredded Highest Posterior Density (HPD) intervals using a 
hybrid Tree-Driven Kernel Density Estimator wrapped with boundary reflection filters.

# Mathematical Design
This function bridges discrete topological data analysis with continuous density modeling 
to isolate multi-modal structures for publication reporting and localized Freedman-Diaconis 
histogram tuning. It guarantees that the captured mass strictly matches the target 
and keeps all boundaries bounded by the physical data range.

# Arguments
- `x::Vector{Float64}`: Raw sample coordinates (MCMC draws, particle coordinates, etc.).
- `weights::StatsBase.AbstractWeights`: Core weights corresponding to each sample coordinate.
- `mass::Float64`: Target probability coverage mass metric, bounded strictly between (0.0, 1.0).
- `grid_size::Int=2048`: Resolution of the underlying Riemann evaluation grid. Controls the precision 
  of the mass integration profile vs computational performance cost.
- `return_mass::Bool=false`: If `true`, also return the probability mass contained in each interval.

# Returns
- `intervals::Vector{Tuple{Float64, Float64}}`: A spatially sorted vector of disjoint 
  coordinate tuples `(start_x, end_x)` representing the exact bounds of the discovered modes.
- `masses::Vector{Float64}` (only if `return_mass=true`, returned as `(intervals, masses)`): the mass of
  each interval, integrated exactly under the same piecewise-linear density used to locate the bounds.
  `sum(masses)` equals `mass` up to the bisection tolerance.

# Pipeline Architecture
1. **Boundary Reflection Grid**: Maps mirror-image data coordinates across `minimum(x)` and `maximum(x)` 
   to redirect edge-leakage inward.
2. **Continuous Evaluation**: Replaces point clusters with a smooth Gaussian PDF mesh, filtering 
   out structural shredding.
3. **Water-Level Bisection**: Iterates a 50-step root-finding loop to locate the threshold height 
   yielding the exact target mass under the piecewise-linear density.
4. **Linear Interp Slicing**: Pinpoints boundary-crossings at sub-grid precision.

# Example
```julia

# Calculate exact 89% HPD intervals
intervals = calculate_hpd(xs, ws, 0.89)
```
"""
function calculate_hpd(x::AbstractVector{Float64}, weights::StatsBase.AbstractWeights, mass::Float64; grid_size::Int=2048, return_mass::Bool=false)
    grid, pdf_eval, dx = _kde_grid(x, weights, grid_size)
    true_max = grid[end]

    # --- PHASE 3: EXACT WATER-LEVEL BISECTION ---
    # Mass above the cut is measured on the same piecewise-linear density that Phase 4
    # interpolates, so it is continuous in the cut height.
    y_min, y_max = 0.0, maximum(pdf_eval)
    for iter in 1:50
        y_mid = (y_min + y_max) / 2.0
        if _pl_mass_above(pdf_eval, dx, y_mid) > mass
            y_min = y_mid
        else
            y_max = y_mid
        end
    end
    y_cut = (y_min + y_max) / 2.0
    
    # --- PHASE 4: BOUND-ENFORCED INTERVAL EXTRACTION ---
    intervals = Tuple{Float64, Float64}[]
    masses = Float64[]
    in_interval = false
    start_x = 0.0
    cur_mass = 0.0
    
    for i in 1:grid_size-1
        a, b = pdf_eval[i], pdf_eval[i+1]
        if !in_interval
            if a > y_cut
                start_x = grid[i]  # only reachable at i == 1
                in_interval = true
            elseif b > y_cut
                # Linear interp crossing (a <= y_cut < b)
                start_x = grid[i] + (y_cut - a) / (b - a) * dx
                in_interval = true
            end
        end
        if in_interval
            cur_mass += _pl_segment_mass_above(a, b, y_cut, dx)
            if b <= y_cut
                # Linear interp crossing (a > y_cut >= b)
                end_x = grid[i] + (a - y_cut) / (a - b) * dx
                push!(intervals, (start_x, end_x))
                push!(masses, cur_mass)
                in_interval = false
                cur_mass = 0.0
            end
        end
    end
    
    if in_interval
        push!(intervals, (start_x, true_max))
        push!(masses, cur_mass)
    end
    
    return return_mass ? (intervals, masses) : intervals
end

# Exact integral of the linear segment (a -> b over width dx) over the region where it exceeds y.
function _pl_segment_mass_above(a, b, y, dx)
    if a > y && b > y
        return 0.5 * (a + b) * dx
    elseif a > y
        return 0.5 * (a + y) * (a - y) / (a - b) * dx
    elseif b > y
        return 0.5 * (b + y) * (b - y) / (b - a) * dx
    end
    return 0.0
end

_pl_mass_above(pdf, dx, y) = sum(_pl_segment_mass_above(pdf[i], pdf[i+1], y, dx) for i in 1:length(pdf)-1)

calculate_hpd(data,mass::Real; kwargs...) = calculate_hpd(data,uweights(length(data)),mass; kwargs...)


"""
    find_density_modes(x, weights; grid_size::Int=2048, min_prominence::Float64=0.01)
    find_density_modes(x; kwargs...)

Identifies distinct modes of the reflected-Gaussian KDE used by [`calculate_hpd`](@ref) by sweeping
the water level from the top of the density downwards and tracking the superlevel-set intervals.
A new disjoint interval appearing is a new mode, and it stays a distinct mode even after it fuses
with another one at a lower level (0-dimensional persistent homology, computed with union-find).

# Arguments
- `x`, `weights`: Samples and their weights.
- `grid_size::Int=2048`: Resolution of the evaluation grid.
- `min_prominence::Float64=0.01`: Modes whose persistence (`height - fusion level`) is below this
  fraction of the maximum density are discarded as KDE ripple, together with their fusion events.
  Use `0.0` to keep every local maximum.

# Returns
A `NamedTuple` `(modes, fusions)`.
- `modes`: sorted by descending height, each `(id, location, height, birth_mass)`. `birth_mass` is
  the smallest HPD mass at which the mode exists as its own interval.
- `fusions`: sorted by descending level, each `(modes=(dying_id, surviving_id), level, mass, location)`.
  `level` is the water level (density) and `mass` the HPD mass at which the two modes merge into one
  interval; the lower mode dies into the higher one. There are `length(modes)-1` fusions.

Masses are exact integrals of the piecewise-linear density, consistent with `calculate_hpd`.
"""
function find_density_modes(x::AbstractVector{Float64}, weights::StatsBase.AbstractWeights; grid_size::Int=2048, min_prominence::Float64=0.01)
    grid, pdf, dx = _kde_grid(x, weights, grid_size)
    n = length(pdf)

    # Sweep from the highest density down (ties broken by index)
    order = sortperm(pdf, rev=true)
    active = falses(n)
    comp = zeros(Int, n)              # component (mode) id of each active node
    parent = Int[]                    # union-find over raw mode ids
    peak = Int[]                      # grid index of each raw mode's peak
    find(a) = (while parent[a] != a; parent[a] = parent[parent[a]]; a = parent[a]; end; a)

    events = NamedTuple{(:dying, :surviving, :level, :location), Tuple{Int,Int,Float64,Float64}}[]
    for i in order
        neigh = Int[]
        i > 1 && active[i-1] && push!(neigh, find(comp[i-1]))
        i < n && active[i+1] && push!(neigh, find(comp[i+1]))
        active[i] = true
        if isempty(neigh)
            push!(parent, length(parent) + 1)
            push!(peak, i)
            comp[i] = length(parent)
        else
            comp[i] = neigh[1]
            if length(neigh) == 2 && neigh[1] != neigh[2]
                # Elder rule: the mode with the higher peak survives (earlier id on ties)
                surv, dying = neigh[1] < neigh[2] ? (neigh[1], neigh[2]) : (neigh[2], neigh[1])
                parent[dying] = surv
                push!(events, (dying=dying, surviving=surv, level=pdf[i], location=grid[i]))
            end
        end
    end

    # Drop low-prominence modes; the global maximum (raw id 1) never dies
    ymax = pdf[peak[1]]
    persistence = Dict(e.dying => pdf[peak[e.dying]] - e.level for e in events)
    keep = [id for id in eachindex(peak) if id == 1 || persistence[id] >= min_prominence * ymax]
    newid = Dict(id => k for (k, id) in enumerate(keep))  # raw ids are already in descending height order

    modes = [(id=newid[id], location=grid[peak[id]], height=pdf[peak[id]],
              birth_mass=_pl_mass_above(pdf, dx, pdf[peak[id]])) for id in keep]
    fusions = [(modes=(newid[e.dying], newid[e.surviving]), level=e.level,
                mass=_pl_mass_above(pdf, dx, e.level), location=e.location)
               for e in events if haskey(newid, e.dying)]
    return (modes=modes, fusions=fusions)
end

find_density_modes(x::AbstractVector{Float64}; kwargs...) = find_density_modes(x, uweights(length(x)); kwargs...)


# ---------------------------------------------------------------------------------------------
# N-dimensional methods. Samples are a `d×n` matrix (columns are samples); the density lives on a
# regular tensor grid with one reflected-Gaussian product kernel, so adjacency is exact. The
# vector methods above are untouched.
# ---------------------------------------------------------------------------------------------

_default_grid_size(d::Int) = d == 1 ? 2048 : d == 2 ? 512 : d == 3 ? 128 : 32
_default_min_prominence(d::Int) = d == 1 ? 0.01 : d == 2 ? 0.05 : 0.1

# Returns (grids, pdf, cellvol, nodew, bandwidth). `pdf` has unit integral under the trapezoid rule, i.e.
# cellvol * sum(pdf .* nodew) == 1, so `pdf[i] * nodew[i] * cellvol` is the mass attributed to node i.
function _kde_grid(X::AbstractMatrix{Float64}, weights::StatsBase.AbstractWeights, grid_size::Int)
    d, n = size(X)
    @assert n == length(weights) "Samples and weights must match."
    w = Float64.(weights) ./ sum(weights)
    h = hierarchicle_lengthscale_estimate(X, weights)

    grids = ntuple(k -> range(minimum(@view X[k, :]), maximum(@view X[k, :]), length=grid_size), d)
    # Per-axis kernel matrices (grid_size × n) with reflection across both data edges
    Ks = map(1:d) do k
        lo, hi = grids[k][1], grids[k][end]
        xk = reshape(X[k, :], 1, n)
        g = collect(grids[k])
        K = @. exp(-0.5 * ((g - xk) / h[k])^2) + exp(-0.5 * ((g - (2lo - xk)) / h[k])^2) + exp(-0.5 * ((g - (2hi - xk)) / h[k])^2)
        K ./= sqrt(2π) * h[k]
    end

    # pdf[i1,...,id] = Σ_j w_j Π_k Ks[k][ik, j]; the last axes are folded into `tail` (first axis fastest)
    tail = reshape(w, 1, n)
    for k in d:-1:2
        tail = reshape(reshape(Ks[k], grid_size, 1, n) .* reshape(tail, 1, :, n), :, n)
    end
    pdf = reshape(Ks[1] * transpose(tail), ntuple(_ -> grid_size, d))

    edge = ones(grid_size); edge[1] = edge[end] = 0.5
    nodew = ones(1)
    for _ in 1:d
        nodew = vec(edge * transpose(nodew))
    end
    nodew = reshape(nodew, size(pdf))
    cellvol = prod(step.(grids))
    pdf ./= cellvol * sum(pdf .* nodew)
    return grids, pdf, cellvol, nodew, h
end

function _neighbour_offsets(d::Int, connectivity::Symbol)
    if connectivity === :face
        return [CartesianIndex(ntuple(k -> k == a ? s : 0, d)) for a in 1:d for s in (-1, 1)]
    elseif connectivity === :full
        return [o for o in CartesianIndices(ntuple(_ -> -1:1, d)) if o != zero(o)]
    end
    throw(ArgumentError("connectivity must be :face or :full"))
end

# Keeps of each basin only the nodes connected to its peak with density >= level * the mode's height; the rest gets label 0.
function _focus_basins(basins, pdf, heights, peaks, offsets, level)
    out = zeros(Int16, size(basins))
    li, ci = LinearIndices(basins), CartesianIndices(basins)
    for (m, start) in enumerate(peaks)
        cut = level * heights[m]
        out[start] = m
        stack = [start]
        while !isempty(stack)
            i = pop!(stack)
            for o in offsets
                J = ci[i] + o
                checkbounds(Bool, basins, J) || continue
                j = li[J]
                (out[j] == 0 && basins[j] == m && pdf[j] >= cut) || continue
                out[j] = m
                push!(stack, j)
            end
        end
    end
    return out
end

"""
    find_density_modes(X::AbstractMatrix, weights; grid_size, min_prominence=_default_min_prominence(d), connectivity=:face, return_details=false, basin_level=0.0)
    find_density_modes(X::AbstractMatrix; kwargs...)

N-dimensional version of [`find_density_modes`](@ref) for a `d×n` matrix of samples (columns are samples).
The density is a reflected-Gaussian product-kernel KDE on a regular tensor grid, with per-axis
bandwidths from the N-D [`hierarchicle_lengthscale_estimate`](@ref).

- `min_prominence`: as in the vector method, but defaults to `0.01`, `0.05`, `0.1` for `d = 1`, `2`, `3+`: with a fixed
  bandwidth the sparse tails of a multivariate KDE produce ripple modes whose relative persistence grows with `d`.
- `grid_size`: grid points *per axis*; defaults to 2048, 512, 64, 24 for `d = 1, 2, 3, 4+`.
- `connectivity`: `:face` (2d neighbours) or `:full` (3^d - 1 neighbours) for connecting grid nodes.

Returns `(modes, fusions)` as in the vector method, except that every `location` is an `NTuple{d,Float64}`
and masses are cell sums of the grid density rather than exact piecewise-linear integrals.

With `return_details=true` the result also carries what the sweep computed anyway, so callers need not repeat it:
`grids`, `pdf`, `cellvol`, `nodew` (the KDE grid, see `_kde_grid`), `bandwidth` (per-axis KDE bandwidths),
`basins` (`Array{Int16,d}`: index into `modes` of the basin every grid node belongs to), `interfaces`
(`Dict` keyed by mode pairs `(i, j)`, `i < j`, with `(density, index, location, n)`: the highest node where the two
basins touch, i.e. the pass between them, and the number of nodes touching both) and `sample_basins`
(`Vector{Int16}`: basin of every sample, from its nearest grid node). Basins of the kept modes are never merged, so
they are separated by the interfaces. A peak removed by `min_prominence` belongs to the basin of the component
it merged into. With `basin_level > 0` each basin is cut down to the nodes connected to its peak whose density is at least
`basin_level` times the mode's `height`; all other nodes (and the samples on them) get label `0` (unclassified), while `interfaces`
stay those of the full partition. The extra bookkeeping happens in the same sweep and costs one extra pass over the grid at most.

# Example
```julia
# 2D samples from two Gaussian blobs, stored as a 2×n matrix
X = hcat(randn(2, 500), randn(2, 500) .+ [5.0, 0.0])

res = find_density_modes(X)
res.modes[1].location    # (x, y) of the highest mode, e.g. (0.03, -0.1)
res.fusions[1].mass      # HPD mass at which the two modes merge
```
"""
function find_density_modes(X::AbstractMatrix{Float64}, weights::StatsBase.AbstractWeights;
                    grid_size::Int=_default_grid_size(size(X, 1)), min_prominence::Float64=_default_min_prominence(size(X, 1)),
                    connectivity::Symbol=:face, return_details::Bool=false, basin_level::Float64=0.0)
    d = size(X, 1)
    grids, pdf, cellvol, nodew, bandwidth = _kde_grid(X, weights, grid_size)
    p = vec(pdf)
    nodemass = vec(pdf .* nodew) .* cellvol
    ci = CartesianIndices(pdf)
    li = LinearIndices(pdf)
    offsets = _neighbour_offsets(d, connectivity)
    loc(i) = ntuple(k -> grids[k][ci[i][k]], d)

    order = sortperm(p, rev=true)
    active = falses(length(p))
    comp = zeros(Int, length(p))
    parent = Int[]
    peak = Int[]
    peakmass = Float64[]              # mass strictly above each raw mode's peak
    find(a) = (while parent[a] != a; parent[a] = parent[parent[a]]; a = parent[a]; end; a)

    # Basin bookkeeping (return_details only). `raw[i]` is the peak (component id at birth) whose basin node i belongs to;
    # raw basins never merge. `absorbed[id]` is the raw basin that peak `id` merged into when it died, and `contacts` the
    # raw basin pairs that touch, with the highest touching node.
    raw = return_details ? zeros(Int32, length(p)) : Int32[]
    absorbed = Int32[]
    contacts = Dict{Tuple{Int32,Int32},NamedTuple{(:density, :index, :n),Tuple{Float64,NTuple{d,Int},Int}}}()
    labs = Int32[]

    events = NamedTuple{(:dying, :surviving, :level, :mass, :location), Tuple{Int,Int,Float64,Float64,NTuple{d,Float64}}}[]
    acc = 0.0                         # mass of nodes processed so far (all strictly higher or tied-earlier)
    for i in order
        I = ci[i]
        cur = 0
        curnb = 0                     # a neighbour in `cur`'s component
        bestnb = 0                    # highest active neighbour
        return_details && empty!(labs)
        for o in offsets
            J = I + o
            checkbounds(Bool, pdf, J) || continue
            j = li[J]
            active[j] || continue
            if return_details
                (bestnb == 0 || p[j] > p[bestnb]) && (bestnb = j)
                raw[j] in labs || push!(labs, raw[j])
            end
            r = find(comp[j])
            if cur == 0
                cur = r
                curnb = j
            elseif r != cur
                surv, dying = cur < r ? (cur, r) : (r, cur)
                if return_details
                    absorbed[dying] = raw[surv == cur ? curnb : j]
                    surv == r && (curnb = j)
                end
                parent[dying] = surv
                push!(events, (dying=dying, surviving=surv, level=p[i], mass=acc, location=loc(i)))
                cur = surv
            end
        end
        active[i] = true
        if cur == 0
            push!(parent, length(parent) + 1)
            push!(peak, i)
            push!(peakmass, acc)
            cur = length(parent)
            if return_details
                push!(absorbed, 0)
                raw[i] = cur
            end
        elseif return_details
            raw[i] = raw[bestnb]
            for a in 1:length(labs)-1, b in a+1:length(labs)
                key = minmax(labs[a], labs[b])
                c = get(contacts, key, nothing)
                contacts[key] = c === nothing ? (density=p[i], index=Tuple(I), n=1) : (; c..., n=c.n + 1)
            end
        end
        comp[i] = cur
        acc += nodemass[i]
    end

    ymax = p[peak[1]]
    persistence = Dict(e.dying => p[peak[e.dying]] - e.level for e in events)
    keep = [id for id in eachindex(peak) if id == 1 || persistence[id] >= min_prominence * ymax]
    newid = Dict(id => k for (k, id) in enumerate(keep))

    modes = [(id=newid[id], location=loc(peak[id]), height=p[peak[id]], birth_mass=peakmass[id]) for id in keep]
    fusions = [(modes=(newid[e.dying], newid[e.surviving]), level=e.level, mass=e.mass, location=e.location)
               for e in events if haskey(newid, e.dying)]
    return_details || return (modes=modes, fusions=fusions)

    # Basin of every raw peak: kept peaks are their own mode, removed ones follow the basin they merged into.
    # `absorbed` points to the raw basin of an older component's node, so the chain ends in a kept mode (peak 1 is kept).
    basin_of = zeros(Int16, length(peak))
    for (id, k) in newid
        basin_of[id] = k
    end
    for id in eachindex(peak)
        basin_of[id] == 0 || continue
        chain = Int[]
        t = id
        while basin_of[t] == 0
            push!(chain, t)
            t = absorbed[t]
        end
        foreach(c -> basin_of[c] = basin_of[t], chain)
    end
    basins = reshape(Int16[basin_of[r] for r in raw], size(pdf))
    basin_level > 0 && (basins = _focus_basins(basins, pdf, [m.height for m in modes], [peak[id] for id in keep], offsets, basin_level))

    interfaces = Dict{Tuple{Int,Int},NamedTuple{(:density, :index, :location, :n),Tuple{Float64,NTuple{d,Int},NTuple{d,Float64},Int}}}()
    for ((a, b), c) in contacts
        ia, ib = Int(basin_of[a]), Int(basin_of[b])
        ia == ib && continue
        key = minmax(ia, ib)
        old = get(interfaces, key, nothing)
        n = c.n + (old === nothing ? 0 : old.n)
        top = old === nothing || c.density > old.density ? c : old
        interfaces[key] = (density=top.density, index=top.index, location=ntuple(k -> grids[k][top.index[k]], d), n=n)
    end

    sample_basins = Int16[basins[CartesianIndex(ntuple(k -> clamp(round(Int, (X[k, n] - first(grids[k])) / step(grids[k])) + 1, 1, grid_size), d))]
                          for n in axes(X, 2)]
    return (modes=modes, fusions=fusions, grids=grids, pdf=pdf, cellvol=cellvol, nodew=nodew, bandwidth=bandwidth,
            basins=basins, interfaces=interfaces, sample_basins=sample_basins)
end

find_density_modes(X::AbstractMatrix{Float64}; kwargs...) = find_density_modes(X, uweights(size(X, 2)); kwargs...)

"""
    calculate_hpd(X::AbstractMatrix, weights, mass; grid_size, return_mass=false, connectivity=:face)
    calculate_hpd(X::AbstractMatrix, mass; kwargs...)

N-dimensional highest-density region for a `d×n` sample matrix, on the grid of [`find_density_modes`](@ref).
Returns `(level, region, components, grids)`: `region` is a `BitArray{d}` of grid nodes with density
at or above `level` (the smallest region whose cell-sum mass reaches `mass`), and `components` labels its
connected components (0 outside). With `return_mass=true` also `mass` (total) and `masses` (per component).

# Example
```julia
X = hcat(randn(2, 500), randn(2, 500) .+ [5.0, 0.0])   # 2×n samples

hpd = calculate_hpd(X, 0.89, return_mass=true)
hpd.region        # BitMatrix over the grid: true inside the 89% region
hpd.components    # integer labels of its connected pieces (here likely 2)
hpd.masses        # mass of each piece
```
"""
function calculate_hpd(X::AbstractMatrix{Float64}, weights::StatsBase.AbstractWeights, mass::Float64;
                       grid_size::Int=_default_grid_size(size(X, 1)), return_mass::Bool=false, connectivity::Symbol=:face)
    d = size(X, 1)
    grids, pdf, cellvol, nodew, bandwidth = _kde_grid(X, weights, grid_size)
    p = vec(pdf)
    nodemass = vec(pdf .* nodew) .* cellvol
    order = sortperm(p, rev=true)
    cum = cumsum(nodemass[order])
    k = min(searchsortedfirst(cum, mass), length(cum))
    level = p[order[k]]
    region = pdf .>= level

    components = zeros(Int, size(pdf))
    ci = CartesianIndices(pdf)
    offsets = _neighbour_offsets(d, connectivity)
    ncomp = 0
    stack = CartesianIndex{d}[]
    for I in ci
        (region[I] && components[I] == 0) || continue
        ncomp += 1
        components[I] = ncomp
        push!(stack, I)
        while !isempty(stack)
            K = pop!(stack)
            for o in offsets
                J = K + o
                if checkbounds(Bool, pdf, J) && region[J] && components[J] == 0
                    components[J] = ncomp
                    push!(stack, J)
                end
            end
        end
    end

    res = (level=level, region=region, components=components, grids=grids)
    if return_mass
        nm = reshape(nodemass, size(pdf))
        masses = zeros(ncomp)
        for I in ci
            c = components[I]
            c > 0 && (masses[c] += nm[I])
        end
        return merge(res, (mass=sum(masses), masses=masses))
    end
    return res
end

calculate_hpd(X::AbstractMatrix{Float64}, mass::Real; kwargs...) = calculate_hpd(X, uweights(size(X, 2)), Float64(mass); kwargs...)

"""
    region_boxes(region::AbstractArray{Bool}, grids)
    region_boxes(hpd)

Decompose a boolean region mask (e.g. from the N-D [`calculate_hpd`](@ref)) into disjoint axis-aligned boxes
whose union is exactly the masked grid nodes. Each box is an `NTuple{d,Tuple{Float64,Float64}}` of
`(lower, upper)` grid coordinates per axis, so in 2D `((lb_x, ub_x), (lb_y, ub_y))`. A box covering a single
node along an axis has `lower == upper`.

The decomposition is greedy (grow along axis 1, then axis 2, ...), so it is exact but not minimal in the
number of boxes. Every box lies inside a single connected component. In 1D this gives the intervals of the
region at grid resolution (without the sub-grid interpolation of the vector `calculate_hpd`).

# Example
```julia
hpd = calculate_hpd(X, 0.89)          # X is 2×n
for ((xlo, xhi), (ylo, yhi)) in region_boxes(hpd)
    @show xlo, xhi, ylo, yhi
end
```
"""
function region_boxes(region::AbstractArray{Bool,d}, grids::NTuple{d,<:AbstractVector}) where {d}
    @assert size(region) == length.(grids) "Region size and grids must match."
    free = BitArray(region)           # region nodes not yet covered by a box
    boxes = NTuple{d,Tuple{Float64,Float64}}[]
    for I in CartesianIndices(region)
        free[I] || continue
        lo = Tuple(I)
        hi = collect(lo)
        for a in 1:d
            while hi[a] < size(region, a)
                slab = ntuple(b -> b < a ? (lo[b]:hi[b]) : b == a ? (hi[a]+1:hi[a]+1) : (lo[b]:lo[b]), d)
                all(@view free[slab...]) || break
                hi[a] += 1
            end
        end
        free[ntuple(b -> lo[b]:hi[b], d)...] .= false
        push!(boxes, ntuple(b -> (Float64(grids[b][lo[b]]), Float64(grids[b][hi[b]])), d))
    end
    return boxes
end

region_boxes(hpd::NamedTuple) = region_boxes(hpd.region, hpd.grids)
