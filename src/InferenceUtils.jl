module InferenceUtils

export pairkdeplot, pairkdeplot!

export calculate_spi, calculate_hpd, find_density_modes, region_boxes

export hierarchicle_lengthscale_estimate

export estimate_number_of_bins

export uncertainty_decimal_places, confidence_formatter, group_duplicates

export sbc

export modified_band_depth

using Distributions
using StatsBase, Statistics
using Roots
using KernelDensity
using Printf: @sprintf
using StatsFuns
using Optim

# Pre-define functions for ext to attach to
function pairkdeplot end
function pairkdeplot! end
function confidence_formatter end

include("lengthscale.jl")
include("credible_intervals.jl")
include("misc.jl")
include("sbc.jl")
include("functional_depth.jl")


end # module InferenceUtils
