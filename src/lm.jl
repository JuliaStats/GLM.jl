"""
    LmResp

Encapsulates the response for a linear model

# Members

- `mu`: current value of the mean response vector or fitted value
- `offset`: optional offset added to the linear predictor to form `mu`
  (may be of length 0)
- `weights`: weights for observations (as `AbstractWeights`)
- `y`: observed response vector
"""
mutable struct LmResp{V<:FPVector,W<:AbstractWeights} <: ModResp  # response in a linear model
    mu::V                                  # mean response
    offset::V                              # offset added to linear predictor (may have length 0)
    weights::W                             # prior weights
    y::V                                   # response
    function LmResp{V,W}(mu::V, off::V, weights::W, y::V) where {V,W}
        n = length(y)
        nμ = length(mu)
        lw = length(weights)
        lo = length(off)
        if nμ != n
            throw(DimensionMismatch("lengths of `mu` and `y` ($nμ, $n) are not equal"))
        end
        if lw != n
            throw(DimensionMismatch("weights must have length $n but was $lw"))
        end
        if lo != 0 && lo != n
            throw(DimensionMismatch("offset must have length $n but was $lo"))
        end
        return new{V,W}(mu, off, weights, y)
    end
end

function LmResp(y::AbstractVector{<:Real}, weights::AbstractWeights)
    # Instead of convert(Vector{Float64}, y) to be more ForwardDiff friendly
    _y = convert(Vector{float(eltype(y))}, y)
    return LmResp{typeof(_y),typeof(weights)}(zero(_y), zero(_y), weights, _y)
end

LmResp(y::AbstractVector{<:Real}) = LmResp(y, uweights(length(y)))

function updateμ!(r::LmResp{V}, linPr::V) where {V<:FPVector}
    n = length(linPr)
    length(r.y) == n || error("length(linPr) is $n, should be $(length(r.y))")
    length(r.offset) == 0 ? copyto!(r.mu, linPr) : broadcast!(+, r.mu, linPr, r.offset)
    return deviance(r)
end

updateμ!(r::LmResp{V}, linPr) where {V<:FPVector} = updateμ!(r, convert(V, vec(linPr)))

function deviance(r::LmResp)
    y = r.y
    mu = r.mu
    weights = r.weights
    if weights isa UnitWeights
        v = zero(eltype(y)) + zero(eltype(y))
        @inbounds @simd for i in eachindex(y, mu)
            v += abs2(y[i] - mu[i])
        end
    else
        v = zero(eltype(y)) + zero(eltype(y)) * zero(eltype(weights))
        @inbounds @simd for i in eachindex(y, mu, weights)
            v += abs2(y[i] - mu[i]) * weights[i]
        end
    end
    return weights isa ProbabilityWeights ? v ./ (sum(weights) / length(y)) : v
end

weights(r::LmResp) = r.weights
function isweighted(r::LmResp)
    return weights(r) isa Union{AnalyticWeights,FrequencyWeights,ProbabilityWeights}
end

nobs(r::LmResp{<:Any,<:FrequencyWeights}) = sum(r.weights)
function nobs(r::LmResp{<:Any,<:AbstractWeights})
    return oftype(sum(one(eltype(r.weights))), length(r.y))
end

working_weights(r::LmResp) = r.weights

function loglikelihood(r::LmResp{<:Any,<:Union{UnitWeights,FrequencyWeights}})
    n = nobs(r)
    return -n / 2 * (log(2π * deviance(r) / n) + 1)
end

function loglikelihood(r::LmResp{<:Any,<:AnalyticWeights})
    N = length(r.y)
    n = sum(log, weights(r))
    return (n - N * (log(2π * deviance(r) / N) + 1)) / 2
end

function loglikelihood(r::LmResp{<:Any,<:ProbabilityWeights})
    throw(ArgumentError("The `loglikelihood` for probability weighted models is not currently supported."))
end

function residuals(r::LmResp; weighted::Bool=false)
    wts = weights(r)
    if weighted && isweighted(r)
        sqrt.(wts) .* (r.y .- r.mu)
    else
        r.y .- r.mu
    end
end

link(rr::LmResp) = IdentityLink()

"""
    LinearModel

A combination of a [`LmResp`](@ref), a [`LinPred`](@ref),
and possibly a `FormulaTerm`

# Members

- `rr`: a `LmResp` object
- `pp`: a `LinPred` object
- `f`: either a `FormulaTerm` object or `nothing`
"""
struct LinearModel{L<:LmResp,T<:LinPred} <: LinPredModel
    rr::L
    pp::T
    formula::Union{FormulaTerm,Nothing}
end

LinearAlgebra.cholesky(x::LinearModel) = cholesky(x.pp)

function StatsBase.fit!(obj::LinearModel)
    delbeta!(obj.pp, obj.rr.y)
    obj.pp.beta0 .= obj.pp.delbeta
    updateμ!(obj.rr, linpred(obj.pp, zero(eltype(obj.rr.y))))
    return obj
end

# Ensure the response and model matrix use a common floating-point precision.
function promote_lm_inputs(X, y)
    Tx, Ty = float(eltype(X)), float(eltype(y))
    T = promote_type(Tx, Ty)
    return (Tx === T ? X : T.(X)), (Ty === T ? y : T.(y))
end

const FIT_LM_DOC = """
    In the first method, `formula` must be a
    [StatsModels.jl `Formula` object](https://juliastats.org/StatsModels.jl/stable/formula/)
    and `data` a table (in the [Tables.jl](https://tables.juliadata.org/stable/) definition, e.g. a data frame).
    In the second method, `X` must be a matrix holding values of the independent variable(s)
    in columns (including if appropriate the intercept), and `y` must be a vector holding
    values of the dependent variable.

    # Keyword Arguments
    $COMMON_FIT_KWARGS_DOCS
    """

"""
    fit(LinearModel, formula::FormulaTerm, data; <keyword arguments>)
    fit(LinearModel, X::AbstractMatrix, y::AbstractVector; <keyword arguments>)

Fit a linear model to data.

$FIT_LM_DOC
"""
function fit(::Type{LinearModel}, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
             weights::AbstractVector{<:Real}=uweights(length(y)),
             dropcollinear::Bool=true, method::Symbol=:qr)
    check_weights(weights)
    X, y = promote_lm_inputs(X, y)
    if method === :cholesky
        fit!(LinearModel(LmResp(y, weights), cholpred(X, dropcollinear, weights), nothing))
    elseif method === :qr
        fit!(LinearModel(LmResp(y, weights), qrpred(X, dropcollinear, weights), nothing))
    else
        throw(ArgumentError("The only supported values for keyword argument `method` are `:cholesky` and `:qr`."))
    end
end

function fit(::Type{LinearModel}, f::FormulaTerm, data;
             weights::Union{AbstractVector{<:Real},Symbol,AbstractString}=uweights(0),
             dropcollinear::Bool=true,
             method::Symbol=:qr,
             contrasts::AbstractDict{Symbol}=Dict{Symbol,Any}())
    f, y, X, weightsvec = modelframe(f, data, weights, contrasts, LinearModel)
    check_weights(weightsvec)
    X, y = promote_lm_inputs(X, y)
    if method === :cholesky
        fit!(LinearModel(LmResp(y, weightsvec), cholpred(X, dropcollinear, weightsvec), f))
    elseif method === :qr
        fit!(LinearModel(LmResp(y, weightsvec), qrpred(X, dropcollinear, weightsvec), f))
    else
        throw(ArgumentError("The only supported values for keyword argument `method` are `:cholesky` and `:qr`."))
    end
end

"""
    lm(formula::FormulaTerm, data; <keyword arguments>)
    lm(X::AbstractMatrix, y::AbstractVector; <keyword arguments>)

Fit a linear model to data.
An alias for `fit(LinearModel, ...)`.

$FIT_LM_DOC
"""
function lm(X::AbstractMatrix, y::AbstractVector;
            weights::Union{AbstractVector{<:Real},Symbol,AbstractString}=uweights(length(y)),
            dropcollinear::Bool=true,
            method::Symbol=:qr)
    return fit(LinearModel, X, y; weights, dropcollinear, method)
end

function lm(f::FormulaTerm, data;
            weights::Union{AbstractVector{<:Real},Symbol,AbstractString}=uweights(0),
            dropcollinear::Bool=true,
            method::Symbol=:qr,
            contrasts::AbstractDict{Symbol}=Dict{Symbol,Any}())
    return fit(LinearModel, f, data; weights, dropcollinear, method, contrasts)
end

dof(x::LinearModel) = linpred_rank(x.pp) + 1

"""
    deviance(obj::LinearModel)

For linear models, the deviance is equal to the residual sum of squares (RSS).
"""
deviance(obj::LinearModel) = deviance(obj.rr)

"""
    nulldeviance(obj::LinearModel)

For linear models, the deviance of the null model is equal to the total sum of squares (TSS).
"""
function nulldeviance(obj::LinearModel)
    y = obj.rr.y
    weights = obj.pp.weights
    if hasintercept(obj)
        m = mean(y, weights)
    else
        m = zero(eltype(y))
    end

    v = zero(eltype(y)) * zero(eltype(weights))
    if weights isa UnitWeights
        @inbounds @simd for i in eachindex(y)
            v += abs2(y[i] - m)
        end
    else
        @inbounds @simd for i in eachindex(y, weights)
            v += abs2(y[i] - m) * weights[i]
        end
    end
    return v
end

function nullloglikelihood(m::LinearModel)
    wts = weights(m)
    if wts isa Union{UnitWeights,FrequencyWeights}
        n = nobs(m)
        -n / 2 * (log(2π * nulldeviance(m) / n) + 1)
    else
        throw(ArgumentError("The `nullloglikelihood` for probability weighted models is not currently supported."))
    end
end

loglikelihood(obj::LinearModel) = loglikelihood(obj.rr)

r2(obj::LinearModel) = 1 - deviance(obj) / nulldeviance(obj)
function adjr2(obj::LinearModel)
    return 1 - (1 - r²(obj)) * (nobs(obj) - hasintercept(obj)) / dof_residual(obj)
end

working_residuals(x::LinearModel) = residuals(x)

function dispersion(x::LinearModel, sqr::Bool=false)
    dofr = dof_residual(x)
    ssqr = deviance(x.rr) / dofr
    dofr > 0 || return oftype(ssqr, Inf)
    return sqr ? ssqr : sqrt(ssqr)
end

function coeftable(mm::LinearModel; level::Real=0.95)
    cc = coef(mm)
    dofr = dof_residual(mm)
    se = stderror(mm)
    tt = cc ./ se
    if dofr > 0
        p = ccdf.(Ref(FDist(1, dofr)), abs2.(tt))
        ci = se * quantile(TDist(dofr), (1 - level) / 2)
    else
        p = [isnan(t) ? NaN : 1.0 for t in tt]
        ci = [isnan(t) ? NaN : -Inf for t in tt]
    end
    levstr = isinteger(level * 100) ? string(Integer(level * 100)) : string(level * 100)
    cn = coefnames(mm)
    return CoefTable(hcat(cc, se, tt, p, cc + ci, cc - ci),
                     ["Coef.", "Std. Error", "t", "Pr(>|t|)", "Lower $levstr%",
                      "Upper $levstr%"],
                     cn, 4, 3)
end

"""
    predict(mm::LinearModel, newx::AbstractMatrix;
            interval::Union{Symbol,Nothing} = nothing, level::Real = 0.95)

If `interval` is `nothing` (the default), return a vector with the predicted values
for model `mm` and new data `newx`.
Otherwise, return a vector with the predicted values, as well as vectors with
the lower and upper confidence bounds for a given `level` (0.95 equates alpha = 0.05).
Valid values of `interval` are `:confidence` delimiting the  uncertainty of the
predicted relationship, and `:prediction` delimiting estimated bounds for new data points.
"""
function predict(mm::LinearModel, newx::AbstractMatrix;
                 interval::Union{Symbol,Nothing}=nothing, level::Real=0.95)
    retmean = similar(view(newx, :, 1))
    if interval === nothing
        res = retmean
        predict!(res, mm, newx)
    else
        res = (prediction=retmean, lower=similar(retmean), upper=similar(retmean))
        predict!(res, mm, newx; interval=interval, level=level)
    end
    return res
end

function StatsModels.predict!(res::Union{AbstractVector,
                                         NamedTuple{(:prediction, :lower, :upper),
                                                    <:NTuple{3,AbstractVector}}},
                              mm::LinearModel, newx::AbstractMatrix;
                              interval::Union{Symbol,Nothing}=nothing,
                              level::Real=0.95)
    if interval === nothing
        res isa AbstractVector ||
            throw(ArgumentError("`res` must be a vector when `interval == nothing` or is omitted"))
        length(res) == size(newx, 1) ||
            throw(DimensionMismatch("length of `res` must equal the number of rows in `newx`"))
        res .= newx * coef(mm)
    elseif mm.pp isa DensePredChol &&
           mm.pp.chol isa CholeskyPivoted &&
           mm.pp.chol.rank < size(mm.pp.chol, 2)
        throw(ArgumentError("prediction intervals are currently not implemented " *
                            "when some independent variables have been dropped " *
                            "from the model due to collinearity"))
    elseif mm.pp isa DensePredQR && rank(mm.pp.qr.R) < size(mm.pp.qr.R, 2)
        throw(ArgumentError("prediction intervals are currently not implemented " *
                            "when some independent variables have been dropped " *
                            "from the model due to collinearity"))
    else
        res isa NamedTuple ||
            throw(ArgumentError("`res` must be a `NamedTuple` when `interval` is " *
                                "`:confidence` or `:prediction`"))
        prediction, lower, upper = res
        length(prediction) == length(lower) == length(upper) == size(newx, 1) ||
            throw(DimensionMismatch("length of vectors in `res` must equal the number of rows in `newx`"))
        isweighted(mm) &&
            error("prediction with confidence intervals not yet implemented for weighted regression")
        dev = deviance(mm)
        dofr = dof_residual(mm)
        ret = diag(newx * vcov(mm) * newx')
        if interval == :prediction
            ret .+= dev / dofr
        elseif interval != :confidence
            error("only :confidence and :prediction intervals are defined")
        end
        ret .= quantile(TDist(dofr), (1 - level) / 2) .* sqrt.(ret)
        prediction .= newx * coef(mm)
        lower .= prediction .+ ret
        upper .= prediction - +ret
    end
    return res
end

function confint(obj::LinearModel; level::Real=0.95)
    return hcat(coef(obj), coef(obj)) +
           stderror(obj) *
           quantile(TDist(dof_residual(obj)), (1.0 - level) / 2.0) * [1.0 -1.0]
end

function momentmatrix(m::LinearModel)
    X = modelmatrix(m)
    r = residuals(m)
    mm = X .* r
    isweighted(m) && (mm .*= weights(m))
    return mm
end

invloglikhessian(m::LinearModel) = inverse(m.pp)

function varstruct(x::LinearModel)
    wrkwt = working_weights(x)
    wrkres = working_residuals(x)
    r = wrkwt .* wrkres
    return r, one(eltype(r))
end

"""
    cooksdistance(obj::LinearModel)

Compute [Cook's distance](https://en.wikipedia.org/wiki/Cook%27s_distance)
for each observation in linear model `obj`, giving an estimate of the influence
of each data point.
"""
function StatsBase.cooksdistance(obj::LinearModel)
    u = residuals(obj; weighted=isweighted(obj))
    mse = dispersion(obj, true)
    k = dof(obj) - 1
    hii = leverage(obj)
    D = @. u^2 * (hii / (1 - hii)^2) / (k * mse)
    return D
end
