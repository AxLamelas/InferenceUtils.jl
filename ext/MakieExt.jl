module MakieExt

using InferenceUtils

import InferenceUtils: pairkdeplot, pairkdeplot!, confidence_formatter

using Makie
using KernelDensity
using StatsBase
using Printf: @sprintf

Makie.@recipe PairKDEPlot (x, y) begin
	n = 200
	weights = Makie.automatic
end

function update_limits!(xp_v, yp_v, z_v, lv_v)
	sel = findall(>(lv_v[end]), z_v)
	if !isempty(sel)
		xlb, xub = getindex.(Ref(xp_v), extrema(getindex.(sel, 1)))
		ylb, yub = getindex.(Ref(yp_v), extrema(getindex.(sel, 2)))
		xr, yr = xub - xlb, yub - ylb

		limits!(
			xlb - 0.05 * xr, xub + 0.05 * xr,
			ylb - 0.05 * yr, yub + 0.05 * yr
		)
	end
end

function Makie.plot!(p::PairKDEPlot)
	z_and_levels = lift(p[:x], p[:y], p[:weights], p[:n]) do x_val, y_val, possibly_w_val, n_val
		w_val = possibly_w_val === Makie.automatic ? uweights(length(x_val)) : weights(possibly_w_val)

		xbw = hierarchicle_lengthscale_estimate(x_val, w_val)
		ybw = hierarchicle_lengthscale_estimate(y_val, w_val)

		den = kde((x_val, y_val); bandwidth = (xbw, ybw),weights=w_val)

		xp = range(extrema(x_val)..., length = n_val)
		yp = range(extrema(y_val)..., length = n_val)
		ik = InterpKDE(den)

		z = map(Iterators.product(xp, yp)) do (xi, yi)
			max(eps(), pdf(ik, xi, yi))
		end

		level_probs = range(0.05, step = 0.1, length = 9)
		levels = Vector{eltype(z)}(undef, length(level_probs))
		order = sortperm(vec(z), rev = true)

		dV = step(xp) * step(yp)
		nz = sum(z * dV)
		c = 0.0
		j = 1
		for i in order
			c += z[i] * dV
			if c >= level_probs[j] * nz
				levels[j] = z[i]
				if j == length(levels)
					break
				end
				j += 1 
			end
		end

		return xp, yp, z, levels
	end

	xp = lift(res -> res[1], z_and_levels)
	yp = lift(res -> res[2], z_and_levels)
	z  = lift(res -> res[3], z_and_levels)
	lv = lift(res -> res[4], z_and_levels)

    contour!(p,xp, yp, z, levels = lv)
    update_limits!(to_value(xp), to_value(yp), to_value(z), to_value(lv))

    onany(update_limits!, xp, yp, z, lv)

    return p
end

function confidence_formatter(low::Real,mid::Real,high::Real)
	err_low = mid-low
	err_high = high - mid

	digits_after_dot = uncertainty_decimal_places(low,mid,high)
    use_scientific = digits_after_dot > 4

    if use_scientific
        if round(err_low, digits=digits_after_dot) == round(err_high, digits=digits_after_dot)
            title = Makie.rich(
                "(",
                @sprintf("%.1f", mid*10^(digits_after_dot-1)),
                " ± ",
                @sprintf("%.1f", err_high*10^(digits_after_dot-1)),
                ") × 10",
                Makie.superscript(@sprintf("-%d", digits_after_dot-1))
            )
        else
            title = Makie.rich(
                "( ",
                @sprintf("%.1f", mid*10^(digits_after_dot-1)),
                Makie.left_subsup(
                    @sprintf("-%.1f", err_low*10^(digits_after_dot-1)),
                    @sprintf("+%.1f", err_high*10^(digits_after_dot-1))
                ),
                " ) × 10",
                Makie.superscript(@sprintf("-%d", digits_after_dot-1))
            )
        end
    else
        if round(err_low, digits=digits_after_dot) == round(err_high, digits=digits_after_dot)
            title = Makie.rich(
                @sprintf("%.*f", digits_after_dot, mid,),
                " ± ",
                @sprintf("%.*f", digits_after_dot, err_high),
            )
        else
            title = Makie.rich(
                @sprintf("%.*f", digits_after_dot, mid),
                Makie.left_subsup(
                    @sprintf("-%.*f", digits_after_dot, err_low),
                    @sprintf("+%.*f", digits_after_dot, err_high),
                )
            )
        end
    end

    return title
end


end # module
