"""
	_equal_weights(test_quant_pos_samples)

Default `weights` for [`sbc`](@ref) and [`sbc_γ`](@ref): uniform weights for each posterior
sample vector in `test_quant_pos_samples`.
"""
@inline function _equal_weights(test_quant_pos_samples)
	fill(uweights(length(first(test_quant_pos_samples))),length(test_quant_pos_samples))
end

"""
	_rank_statistic(test_quant_sim, test_quant_pos_samples, weights)

Weighted (possibly-continuized) rank statistic used by both [`sbc`](@ref) and [`sbc_γ`](@ref):
for each simulation `i`, the fraction of `test_quant_pos_samples[i]` (weighted by `weights[i]`)
that falls below `test_quant_sim[i]`. This is the discrete PIT value of Eq. (2) in
Säilynoja et al. (2022), computed with a strict `<` comparison (no randomized tie-breaking).
Under a well-calibrated model, the returned values are (discrete-)uniform on `[0, 1]`.
"""
@inline function _rank_statistic(test_quant_sim,test_quant_pos_samples,weights)
	map(test_quant_sim,test_quant_pos_samples,weights) do tsim,tpos,w
		ws = sum(w)
		t = zero(ws)
		@inbounds for i in eachindex(tpos)
			if tpos[i] < tsim
				t += w[i]
			end
		end
		clamp(t / ws,0,1) # due to numerical precision
	end
end

"""
	sbc(test_quant_sim, test_quant_pos_samples, weights=_equal_weights(test_quant_pos_samples))

Simulation-based calibration (SBC) rank statistics and their empirical CDF, following
Talts et al. (2020) / Säilynoja et al. (2022).

For each prior simulation `i`, `test_quant_sim[i]` is the true/simulated value of some test
quantity and `test_quant_pos_samples[i]` are draws of the same quantity from the posterior
fit to data simulated from `test_quant_sim[i]`. The rank statistic (see [`_rank_statistic`](@ref))
is the weighted fraction of `test_quant_pos_samples[i]` below `test_quant_sim[i]`; under
calibration it is (discrete-)uniform on `[0, 1]`.

`empirical_cdf` is this rank statistic's ECDF evaluated at `z_i = i / n`, `i = 0, …, n`
(`n = length(test_quant_sim)`), matching Eq. (4)/(7) of Säilynoja et al. (2022) — the
representation used by [`sbc_probability_inside_traj`](@ref) and [`sbc_credible_bounds`](@ref)
to build simultaneous confidence bands for this ECDF.

Returns a `NamedTuple` `(;rank_statistic, empirical_cdf)`.
"""
function sbc(
	test_quant_sim::AbstractVector{T},
	test_quant_pos_samples::AbstractVector{<:AbstractVector{T}},
	weights::AbstractVector{<:StatsBase.AbstractWeights} = _equal_weights(test_quant_pos_samples)) where T

	n_prior_samples = length(test_quant_sim)

	rank_statistic = _rank_statistic(test_quant_sim,test_quant_pos_samples,weights)

	# Both the evaluation grid z and rank_statistic are scanned in increasing order, so a
	# single sort + two-pointer sweep replaces the O(n^2) count(<=(zi), rank_statistic) below.
	sorted_rank_statistic = sort(rank_statistic)
	empirical_cdf = Vector{Float64}(undef,n_prior_samples+1)
	empirical_cdf[1] = zero(Float64)
	idx = 1
	@inbounds for i in 1:n_prior_samples
		zi = i / n_prior_samples
		while idx <= n_prior_samples && sorted_rank_statistic[idx] <= zi
			idx += 1
		end
		empirical_cdf[i+1] = (idx - 1) / n_prior_samples
	end

	return (;rank_statistic,empirical_cdf)
end

"""
	sbc_γ(test_quant_sim, test_quant_pos_samples, weights=_equal_weights(test_quant_pos_samples))

Achieved simultaneous-band significance level of the SBC rank-statistic ECDF (see [`sbc`](@ref)),
tracked as a function of the number of prior simulations used, `j = 1, …, n`
(`n = length(test_quant_sim)`).

For each prefix length `j`, this applies the closed-form γ formula of Eq. (13) in
Säilynoja et al. (2022) — `γ = 2 minᵢ{min(Bin(R|j,zᵢ), 1 - Bin(R-1|j,zᵢ))}`, evaluated over the
grid `zᵢ = i/S`, `i = 1, …, S-1` (`S` = number of posterior samples per simulation, i.e. the
discrete support size of the rank statistic) — directly to the *observed* rank-statistic
trajectory `rank_statistic[1:j]`, rather than to simulated null draws as in the paper's
simulation-based method (Sect. 2.2). The result is the smallest γ at which a simultaneous
confidence band of level `1-γ` (see [`sbc_probability_inside_traj`](@ref)) would just barely
still contain the observed trajectory through step `j` — i.e. an ECDF-based significance level
for departure from calibration, computed incrementally as more prior simulations come in.

Returns a `Vector{Float64}` of length `n`, one γ value per prefix length `j`.
"""
function sbc_γ(
	test_quant_sim::AbstractVector{T},
	test_quant_pos_samples::AbstractVector{<:AbstractVector{T}},
	weights::AbstractVector{<:StatsBase.AbstractWeights} = _equal_weights(test_quant_pos_samples)) where T

	n_prior_samples = length(test_quant_sim)
	n_samples = length(first(test_quant_pos_samples))

	# The per-index rank statistic doesn't depend on the prefix length j it's viewed through,
	# so it only needs to be computed once instead of once per j.
	rank_statistic = _rank_statistic(test_quant_sim,test_quant_pos_samples,weights)

	zgrid = (1:n_samples-1) ./ n_samples

	# Maintaining the growing prefix in sorted order turns count(<=(zp), ...) into a binary
	# search (searchsortedlast) instead of an O(j) linear scan for each of the n_samples-1
	# grid points, at every one of the n_prior_samples steps.
	sorted_prefix = Float64[]
	sizehint!(sorted_prefix,n_prior_samples)

	γsample = Vector{Float64}(undef,n_prior_samples)
	@inbounds for j in 1:n_prior_samples
		x = rank_statistic[j]
		insert!(sorted_prefix,searchsortedfirst(sorted_prefix,x),x)

		γsample[j] = 2*minimum(zgrid) do zp
			R = searchsortedlast(sorted_prefix,zp)
			min(
				binomcdf(j,zp,R),
				1 - binomcdf(j,zp,R-1),
			)
		end
	end
	return γsample
end

"""
Fill `out[k]` with pmf(Binomial(n,p), lo + k - 1) for k in 1:length(out), i.e. the pmf over the
contiguous integer range lo:hi. Since the range is contiguous, this uses the standard binomial
pmf recurrence pmf(k) = pmf(k-1) * (n-k+1)/k * p/(1-p) after a single general-purpose call to
seed it at k = lo, instead of one general-purpose call per point.
"""
function _binompmf_range!(out::Vector{Float64},n::Int,p::Float64,lo::Int,hi::Int)
	fill!(out,zero(Float64))
	clo, chi = max(lo,0), min(hi,n)
	clo > chi && return out

	if p <= zero(p) || p >= one(p)
		# degenerate at the recurrence's division by zero; the point mass sits at 0 or n
		@inbounds for k in clo:chi
			out[k-lo+1] = binompdf(n,p,k)
		end
		return out
	end

	val = binompdf(n,p,clo)
	out[clo-lo+1] = val
	q = p/(1-p)
	@inbounds for k in (clo+1):chi
		val *= (n-k+1)/k * q
		out[k-lo+1] = val
	end
	return out
end

"""
	sbc_probability_inside_traj(N, γ)

Simultaneous confidence band, at coverage parameter `γ`, for the ECDF of `N` i.i.d.
(discrete-)uniform draws, plus the exact probability that a uniform ECDF trajectory stays
inside that band. Implements the optimization-based method of Sect. 2.3 in
Säilynoja et al. (2022):

  - `lb`, `ub` are the pointwise lower/upper bounds `Lᵢ(γ)`, `Uᵢ(γ)` (Eqs. (11)-(12)) at the
	evaluation points `zᵢ = i/N`, `i = 0, …, N`.
  - The third return value is `Pr(T(γ))` (Eq. (18)/(23)): the probability, under the null
	uniformity assumption, that the *whole* ECDF trajectory stays within `[lb, ub]` at every
	`zᵢ`. It is computed via the Markov-chain recursion of Eqs. (19)-(23), since consecutive
	increments of the scaled ECDF are conditionally binomial given the previous value.

`Pr(T(γ))` is monotonically non-increasing in `γ` but piecewise constant (not continuous), which
[`sbc_credible_bounds`](@ref) exploits via bisection to find `γ` achieving a target coverage.

Returns `(lb, ub, prob)` with `lb`, `ub` vectors of length `N+1` (fractions in `[0, 1]`) and
`prob = Pr(T(γ))` a scalar.
"""
function sbc_probability_inside_traj(N,γ)
  z = (0:N) ./ N
  # binominvcdf returns Float64 (always integer-valued here); converting once to Int lets the
  # ranges below carry Int element type instead of Float64, which _binompmf_range! relies on.
  lb = map(zi -> round(Int,binominvcdf(N,zi,γ/2)), z)
  ub = map(zi -> round(Int,binominvcdf(N,zi,1-γ/2)), z)

  # Seeding pr as a Float64 vector (instead of the Int64 [1] it gets reassigned away from
  # after the first iteration) avoids a type instability that otherwise forces this loop
  # to run in boxed/dynamically-dispatched mode.
  pr = ones(Float64,1)
  @inbounds for i in 1:N
    x2 = lb[i+1]:ub[i+1]
    x1 = lb[i]:ub[i]
    z_tilde = (z[i+1]-z[i])/(1-z[i])

    p = zeros(Float64,length(x2))
    pmf_buf = Vector{Float64}(undef,length(x2))
    for j in eachindex(x1)
      m = x1[j]
      N_tilde = N - m
      prj = pr[j]
      _binompmf_range!(pmf_buf,N_tilde,z_tilde,first(x2)-m,last(x2)-m)
      @inbounds for k in eachindex(x2)
        p[k] += prj * pmf_buf[k]
      end
    end

    pr = p
  end

  return lb ./ N ,ub ./ N,only(pr)
end

"""
	sbc_credible_bounds(n_prior_samples, confidence_level)

Simultaneous confidence band, at level `confidence_level`, for the ECDF of `n_prior_samples`
i.i.d. (discrete-)uniform draws — the band to overlay on an [`sbc`](@ref) rank-statistic ECDF
plot to visually test calibration (Säilynoja et al. 2022, Sect. 2.3).

Finds the coverage parameter `γ` (Eq. (24): `γ̂ = argminᵧ |1 - α - Pr(T(γ))|`, with
`1 - α = confidence_level`) via bisection on `Pr(T(γ))` (see [`sbc_probability_inside_traj`](@ref)),
which is monotonically non-increasing in `γ`; general-purpose local optimizers such as Brent's
method can get trapped on the flat plateaus this step function has for small `n_prior_samples`,
so bisection is used instead to exploit the monotonicity directly. Because `Pr(T(γ))` is also
discontinuous, the exact `confidence_level` generally cannot be met; the γ achieving whichever
of the two achievable coverage levels bracketing the target is closest to it is returned.

Returns a `NamedTuple` `(;lb, ub, γconf)`: the pointwise lower/upper band bounds (each a vector
of length `n_prior_samples+1`, as fractions in `[0, 1]`) and the coverage parameter used to
construct them.
"""
function sbc_credible_bounds(n_prior_samples::Int,confidence_level)
	coverage(γ) = sbc_probability_inside_traj(n_prior_samples,γ)[end]

	# Pr(T(γ)) is monotonically non-increasing but piecewise constant (Säilynoja et al. 2022,
	# Eq. 23 discussion), so a general-purpose local optimizer such as Brent can get trapped
	# on a flat plateau. Bisection exploits the monotonicity directly and is robust to that.
	γlo, γhi = nextfloat(0.), prevfloat(1.)
	for _ in 1:100
		γhi - γlo < 1e-12 && break
		γmid = (γlo + γhi) / 2
		if coverage(γmid) >= confidence_level
			γlo = γmid
		else
			γhi = γmid
		end
	end

	# γlo and γhi bracket the jump where Pr(T(γ)) crosses confidence_level; pick whichever
	# achievable plateau is closest to the target.
	γconf = abs(coverage(γlo) - confidence_level) <= abs(coverage(γhi) - confidence_level) ? γlo : γhi
	lb,ub,_ = sbc_probability_inside_traj(n_prior_samples,γconf)

	return (;lb, ub, γconf)
end
