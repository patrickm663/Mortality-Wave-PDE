# Exact reverse derivative of the same multiple-shooting RK4 objective.
# Store the four stage inputs per step, then propagate sensitivities within
# each ten-year window. No derivative crosses a reset to observed rates.
using Optimization, OptimizationOptimJL, OptimizationOptimisers

function adjoint_loss(U,mask)
    V,R,dV,dR = ntuple(_ -> zeros(100,201),4)
    state = zeros(100,4,100)
    err = zeros(100,50)
    u,a,b,c,d,z,g,h = ntuple(_ -> zeros(100),8)
    weights = (1/12,1/6,1/6,1/12)
    increments = (0.,0.25,0.25,0.5)
    function evaluate(p,G)
        D = W.diff_coeff(p[2])
        r0 = W.softplus(p[3])
        scale = W.sigmoid(p[4])
        L = 2+28scale
        sink = [r0*exp(-x/L) for x in AGES]
        @inbounds for m in 1:201
            s = W.t_sat((m-1)/4)
            for j in 1:100
                B = basis(X_NORM[j],s)
                v,r = p[1],p[5]+sink[j]
                for k in 1:9
                    v += mask[k+5]*p[k+5]*B[k+1]
                    r += 0.04*mask[k+14]*p[k+14]*B[k+1]
                end
                V[j,m] = min(W.softplus(v),1.)
                R[j,m] = r
            end
        end
        sse = 0.
        @inbounds for i in 1:100
            m = 2i-1
            if i%20 == 1
                u .= view(U,:,1+i÷2)
            end
            for (k,q) in enumerate((a,b,c,d))
                y = view(state,:,k,i)
                if k==1
                    y .= u
                else
                    prev = (a,b,c)[k-1]
                    y .= u .+ increments[k] .* prev
                end
                W.mol_rhs_tbl!(q,y,V,R,m+k÷2,1.,1.,D,0.)
            end
            for j in 1:100
                u[j] += (a[j]+2b[j]+2c[j]+d[j])/12
                if iseven(i)
                    e = u[j]-U[j,1+i÷2]
                    err[j,i÷2] = e
                    sse += e*e
                end
            end
        end
        loss = sse/5000 + 1e-5*D^2 + 1e-4*sum(mask[k]*p[k]^2 for k in 6:23)
        isnothing(G) && return loss
        fill!(G,0.)
        fill!(dV,0.)
        fill!(dR,0.)
        dD = 2e-5*D
        @inbounds for i in 100:-1:1
            i%20==0 && fill!(z,0.)
            iseven(i) && (z .+= view(err,:,i÷2) ./ 2500)
            # z is the derivative at the step endpoint. Accumulate all
            # contributions to its input in a, and the next stage in g.
            a .= z
            fill!(g,0.)
            for k in 4:-1:1
                m = 2i-1+k÷2
                fill!(h,0.)
                for j in 1:100
                    w = weights[k]*z[j]+g[j]
                    left,right = j==1 ? (1,2) : (j-1,j)
                    slope = state[right,k,i]-state[left,k,i]
                    dV[j,m] -= w*W_ADULT[j]*slope
                    dR[j,m] -= w
                    adv = w*W_ADULT[j]*V[j,m]
                    h[left] += adv
                    h[right] -= adv
                    if 1<j<100
                        diff = w*W_DIFF[j]
                        dD += diff*(state[j+1,k,i]-2state[j,k,i]+state[j-1,k,i])
                        h[j-1] += diff*D
                        h[j] -= 2diff*D
                        h[j+1] += diff*D
                    end
                end
                a .+= h
                g .= increments[k] .* h
            end
            z .= a
        end
        G[2] = dD*D*(1-2D)
        @inbounds for m in 1:201
            s = W.t_sat((m-1)/4)
            for j in 1:100
                B = basis(X_NORM[j],s)
                dv = V[j,m] < 1 ? dV[j,m]*(-expm1(-V[j,m])) : 0.
                dr = dR[j,m]
                G[1] += dv
                G[3] += dr*exp(-AGES[j]/L)*W.sigmoid(p[3])
                G[4] += dr*sink[j]*AGES[j]/L^2*28scale*(1-scale)
                G[5] += dr
                for k in 1:9
                    G[5+k] += dv*B[k+1]
                    G[14+k] += dr*0.04*B[k+1]
                end
            end
        end
        for k in 6:23
            G[k] = mask[k]*(G[k]+2e-4*p[k])
        end
        loss
    end
end

function refit(U,mask)
    evaluate = adjoint_loss(U,mask)
    p0 = Vector(coldstart())
    fun = OptimizationFunction((u,p) -> evaluate(u,nothing);
                               grad=(G,u,p) -> (evaluate(u,G); G))
    adam = solve(OptimizationProblem(fun,p0),OptimizationOptimisers.Adam(0.03);
                 maxiters=120,progress=false)
    @assert all(isfinite,adam.u)
    lb = solve(OptimizationProblem(fun,copy(adam.u)),OptimizationOptimJL.LBFGS();
               maxiters=90,progress=false)
    best = argmin(u -> evaluate(u,nothing),(adam.u,lb.u))
    p = coldstart()
    p .= best .* mask
    l = evaluate(best,nothing)
    @assert all(isfinite,p) && isfinite(l) && l < evaluate(Vector(coldstart()),nothing)
    @assert isapprox(l,objective(U,mask)(p);rtol=1e-10)
    p,l
end
