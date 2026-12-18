"""
    estimate_number_bins(data, weights)

Applies the Freedman-Diaconis rule using an automatically identified 
disjoint highest density mass width.
"""
function estimate_number_of_bins(data::AbstractVector{<:Real}, weights::StatsBase.AbstractWeights=uweights(length(data)))
    # Compute the global statistical power (Kish's ESS)
    n_eff = (sum(weights)^2) / sum(weights.^2)
    
    # Isolate the core mass width via our true HDI function
	hpd_res = calculate_hpd(data, weights, 0.5)
	iqr_trimmed = sum(int[2]-int[1] for int in hpd_res)
	# spi_res = spi(data,weights,0.5)
	# iqr_trimmed = spi_res.finish - spi_res.start
    
    # Handle mathematical edge cases where data has zero variance
    if iqr_trimmed <= 0
        iqr_trimmed = (maximum(data) - minimum(data)) / 10.0
    end
    
    # Standard Freedman-Diaconis step
    bin_width = 2 * iqr_trimmed / (n_eff^(1/3))
    
    # Calculate total bins required to span the entire range
    total_range = maximum(data) - minimum(data)
    num_bins = ceil(Int, total_range / bin_width)
    
    return num_bins
end

function highest_mode_label(data::AbstractVector{<:Real}, weights::StatsBase.AbstractWeights=uweights(length(data)); hpd_levels = range(1e-3,1-1e-3,length=200))
	inclusion_matrix = zeros(Bool, length(data), length(hpd_levels))
	interval = only(hpd(data,weights,first(hpd_levels)))
	inclusion_matrix[:,1] .= interval[1] .<= data .<= interval[2]

	for (j, mass) in enumerate(hpd_levels)
		if j == 1 continue end

		intervals = calculate_hpd(data,weights,mass)
		active_seeds = view(inclusion_matrix,:,j-1)
		active_intervals = filter(intervals) do int
			any(int[1] <= p <= int[2] for p in view(data,active_seeds)) 
		end
		for int in active_intervals
			inclusion_matrix[:,j] .|= int[1] .<= data .<= int[2]
		end
    end

    # soft_label_probabilities = vec(sum(inclusion_matrix, dims=2) ./ n_hpd_levels)

	return inclusion_matrix[:,end]#soft_label_probabilities
end

function uncertainty_decimal_places(low::Real,mid::Real,high::Real)
	err_low = mid-low
	err_high = high - mid
    largest_error = max(abs(err_high), abs(err_low))
    # Fallback for series with no variance
    if largest_error == 0
        if mid == 0
            digits_after_dot = 0
        else
            digits_after_dot = max(0, 1 - round(Int, log10(abs(mid))))
        end
        return digits_after_dot
    end
    return max(0, 1 - round(Int, log10(largest_error)))
end

function group_duplicates(x::AbstractVector{T}) where T
	groups = Dict{T,Vector{Int}}()
	for (i,v) in enumerate(x)
		if haskey(groups,v)
			push!(groups[v],i)
		else
			groups[v] = [i]
		end
	end
	return groups
end
