# Copyright (c) 2013: Steven G. Johnson and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestCustomBackend

using Test
import NLopt
import MathOptInterface as MOI

struct Square <: MOI.AbstractScalarFunction
    x::MOI.VariableIndex
end

MOI.supports(::MOI.Nonlinear.Model, ::MOI.ObjectiveFunction{Square}) = true
function MOI.set(
    m::MOI.Nonlinear.Model,
    ::MOI.ObjectiveFunction{Square},
    f::Square,
)
    return MOI.Nonlinear.set_objective(
        m,
        MOI.ScalarNonlinearFunction(:^, Any[f.x, 2]),
    )
end

@testset "Backend-defined objective" begin
    m = NLopt.Optimizer()
    MOI.set(m, MOI.RawOptimizerAttribute("algorithm"), :LD_SLSQP)
    x = MOI.add_variable(m)
    MOI.add_constraint(m, x, MOI.GreaterThan(1.0))
    attr = MOI.ObjectiveFunction{Square}()
    @test MOI.supports(m, attr)
    MOI.set(m, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.set(m, attr, Square(x))
    @test MOI.get(m, MOI.ObjectiveFunctionType()) == Square
    MOI.optimize!(m)
    @test MOI.get(m, MOI.VariablePrimal(), x) ≈ 1.0 atol = 1e-6
    @test MOI.get(m, MOI.ObjectiveValue()) ≈ 1.0 atol = 1e-6
    block =
        MOI.NLPBlockData([], MOI.Test.FeasibilitySenseEvaluator(false), true)
    @test_throws ErrorException MOI.set(m, MOI.NLPBlock(), block)
end

end
