function modified_band_depth(curves::AbstractVector{<:AbstractArray})
	N = length(curves)
	nt = N*(N-1)/2
	map(curves) do c
		depth = 0.
		@inbounds for j in 1:length(curves), i in 1:j-1
			ci = curves[i]
			cj = curves[j]
			n = 0
			for k in eachindex(c)
				lb,ub = if ci[k] < cj[k]
					ci[k],cj[k]
				else
					cj[k],ci[k]
				end
				if lb <= c[k] <= ub
					n += 1
				end
			end
			depth += n / length(c)
		end
		return depth / nt
	end
end
