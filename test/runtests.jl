using InferenceUtils, Test, Random, StatsBase

@testset "N-D find_density_modes / calculate_hpd" begin
    Random.seed!(2)
    n = 2000
    cs = [(0.0, 0.0), (5.0, 0.0), (2.5, 4.0)]
    X = reduce(hcat, [[cs[i][1] + 0.7randn(), cs[i][2] + 0.7randn()] for i in rand(1:3, n)])

    r = find_density_modes(X)
    @test length(r.modes) == 3
    @test length(r.fusions) == 2
    @test all(m -> minimum(c -> hypot(m.location[1] - c[1], m.location[2] - c[2]), cs) < 1.0, r.modes)
    @test issorted([f.level for f in r.fusions], rev=true)
    @test issorted([f.mass for f in r.fusions])

    @testset "return_details" begin
        w = uweights(size(X, 2))
        d = find_density_modes(X, w, return_details=true)
        nm = length(d.modes)
        @test d.modes == r.modes
        @test d.fusions == r.fusions
        @test d.bandwidth == hierarchicle_lengthscale_estimate(X, w)
        @test size(d.basins) == size(d.pdf)
        @test all(b -> 1 <= b <= nm, d.basins)
        @test all(k -> count(==(k), d.basins) > 0, 1:nm)
        for m in d.modes   # each peak lies in its own basin
            idx = CartesianIndex(ntuple(k -> argmin(abs.(d.grids[k] .- m.location[k])), 2))
            @test d.basins[idx] == m.id
        end
        @test length(d.interfaces) <= nm * (nm - 1) ÷ 2
        @test all(kv -> kv[1][1] < kv[1][2] && kv[2].n > 0, d.interfaces)
        # each fusion happens at the highest pass between the groups already merged
        grp = collect(1:nm)
        root(a) = (while grp[a] != a; a = grp[a]; end; a)
        for f in d.fusions
            ga, gb = root(f.modes[1]), root(f.modes[2])
            best = maximum(v.density for ((i, j), v) in d.interfaces if Set((root(i), root(j))) == Set((ga, gb)); init=-Inf)
            @test best ≈ f.level
            grp[ga] = gb
        end
        @test length(d.sample_basins) == size(X, 2)
        @test all(i -> d.sample_basins[i] == argmin(c -> hypot(X[1, i] - d.modes[c].location[1], X[2, i] - d.modes[c].location[2]), 1:nm),
                  findall(i -> minimum(c -> hypot(X[1, i] - c[1], X[2, i] - c[2]), cs) < 1.0, 1:size(X, 2)))
    end

    @testset "basin_level" begin
        w = uweights(size(X, 2))
        full = find_density_modes(X, w, return_details=true)
        f = find_density_modes(X, w, return_details=true, basin_level=0.1)
        @test full.basins == find_density_modes(X, w, return_details=true, basin_level=0.0).basins
        @test f.modes == full.modes
        @test count(!=(0), f.basins) < count(!=(0), full.basins)
        for m in f.modes
            nodes = findall(==(m.id), f.basins)
            @test all(f.pdf[nodes] .>= 0.1 * m.height)
            @test all(full.basins[nodes] .== m.id)
            idx = CartesianIndex(ntuple(k -> argmin(abs.(f.grids[k] .- m.location[k])), 2))
            @test f.basins[idx] == m.id
            # connected (face connectivity): flood from the peak reaches every node
            seen = Set([idx]); stack = [idx]
            while !isempty(stack)
                c = pop!(stack)
                for o in (CartesianIndex(1, 0), CartesianIndex(-1, 0), CartesianIndex(0, 1), CartesianIndex(0, -1))
                    n = c + o
                    checkbounds(Bool, f.basins, n) && f.basins[n] == m.id && !(n in seen) && (push!(seen, n); push!(stack, n))
                end
            end
            @test length(seen) == length(nodes)
        end
        @test all(b -> b in 0:length(f.modes), f.sample_basins)
        @test f.interfaces == full.interfaces
    end

    h = calculate_hpd(X, 0.8, return_mass=true)
    @test 0.8 <= h.mass < 0.81
    @test length(h.masses) >= 1
    @test h.mass ≈ sum(h.masses)

    # 1×n matrix agrees with the vector methods
    x = vcat(randn(400), 5 .+ randn(300))
    @test hierarchicle_lengthscale_estimate(reshape(x, 1, :)) == [hierarchicle_lengthscale_estimate(x)]
    m1 = find_density_modes(reshape(x, 1, :)).modes
    mv = find_density_modes(x).modes
    @test length(m1) == length(mv)
    @test all(first(a.location) ≈ b.location for (a, b) in zip(m1, mv))

    @testset "region_boxes" begin
        h2 = calculate_hpd(X, 0.8)
        boxes = region_boxes(h2)
        g = h2.grids
        covered = falses(size(h2.region))
        for ((xl, xh), (yl, yh)) in boxes
            m = (xl .<= g[1] .<= xh) .* transpose(yl .<= g[2] .<= yh)
            @test !any(covered .& m)   # disjoint
            covered .|= m
        end
        @test covered == h2.region
        @test region_boxes(Bool[0,1,1,0,1], (1.0:5.0,)) == [((2.0, 3.0),), ((5.0, 5.0),)]
    end
end
