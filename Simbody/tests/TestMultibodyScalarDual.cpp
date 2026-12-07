/* -------------------------------------------------------------------------- *
 *                               Simbody(tm)                                  *
 * -------------------------------------------------------------------------- *
 * This is part of the SimTK biosimulation toolkit originating from           *
 * Simbios, the NIH National Center for Physics-Based Simulation of           *
 * Biological Structures at Stanford, funded under the NIH Roadmap for        *
 * Medical Research, grant U54 GM072970. See https://simtk.org/home/simbody.  *
 *                                                                            *
 * Portions copyright (c) 2026 Stanford University and the Authors.           *
 * Authors: Nick Bianco                                                       *
 * Contributors:                                                              *
 *                                                                            *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may    *
 * not use this file except in compliance with the License. You may obtain a  *
 * copy of the License at http://www.apache.org/licenses/LICENSE-2.0.         *
 *                                                                            *
 * Unless required by applicable law or agreed to in writing, software        *
 * distributed under the License is distributed on an "AS IS" BASIS,          *
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.   *
 * See the License for the specific language governing permissions and        *
 * limitations under the License.                                             *
 * -------------------------------------------------------------------------- */

// Tests that a State_<T>, with which Simbody's own RigidBodyNode
// computations are evaluated with a user-defined scalar type T, works for the
// minimal forward-mode automatic differentiation type Dual below (the same as
// in SimTKcommon's TestDualScalar.cpp), without depending on any external
// library. The values must equal Simbody's, and the derivatives along a
// random direction must match central differences of Simbody's results, for
// body kinematics, forward and inverse dynamics, mass matrix products, system
// Jacobian products, and kinetic energy, and, for systems with enabled
// constraints, the constraint errors and the constraint forces for given
// multipliers.

// The scalar traits for Dual must be defined before any other SimTKcommon
// header is included.
#include "SimTKcommon/Scalar.h"
#include "SimTKcommon/internal/RealScalarType.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

//==============================================================================
//                                   DUAL
//==============================================================================
// A minimal forward-mode automatic differentiation scalar ("dual number"),
// which carries a value and the derivative of that value along a single
// direction. Deliberately, Dual provides no comparison operators and no
// conversion to bool or double, like symbolic types such as casadi::SX. So any
// code that branches on a value will not compile with Dual.
namespace SimTKDualTest {

class Dual {
public:
    Dual() = default;
    Dual(double value, double deriv = 0) : v(value), d(deriv) {}

    double value() const {return v;}
    double deriv() const {return d;}

    Dual& operator+=(const Dual& b) {v += b.v; d += b.d; return *this;}
    Dual& operator-=(const Dual& b) {v -= b.v; d -= b.d; return *this;}
    Dual& operator*=(const Dual& b) {d = d*b.v + v*b.d; v *= b.v; return *this;}
    Dual& operator/=(const Dual& b)
    {   d = (d*b.v - v*b.d)/(b.v*b.v); v /= b.v; return *this; }

private:
    double v = 0, d = 0;
};

inline Dual operator-(const Dual& a) {return Dual(-a.value(), -a.deriv());}
inline Dual operator+(const Dual& a) {return a;}

#define SimTK_TEST_DUAL_BINARY_OP(OP)                                          \
inline Dual operator OP(Dual a, const Dual& b) {return a OP##= b;}             \
inline Dual operator OP(Dual a, double b)      {return a OP##= Dual(b);}       \
inline Dual operator OP(double a, const Dual& b) {return Dual(a) OP##= b;}     \
inline Dual operator OP(Dual a, int b)         {return a OP##= Dual(b);}       \
inline Dual operator OP(int a, const Dual& b)  {return Dual(a) OP##= b;}
SimTK_TEST_DUAL_BINARY_OP(+)
SimTK_TEST_DUAL_BINARY_OP(-)
SimTK_TEST_DUAL_BINARY_OP(*)
SimTK_TEST_DUAL_BINARY_OP(/)
#undef SimTK_TEST_DUAL_BINARY_OP

// Math functions, found by argument-dependent lookup.
inline Dual sin(const Dual& a)
{   return Dual(std::sin(a.value()),  std::cos(a.value())*a.deriv()); }
inline Dual cos(const Dual& a)
{   return Dual(std::cos(a.value()), -std::sin(a.value())*a.deriv()); }
inline Dual tan(const Dual& a) {
    const double t = std::tan(a.value());
    return Dual(t, (1 + t*t)*a.deriv());
}
inline Dual asin(const Dual& a) {
    return Dual(std::asin(a.value()),
                a.deriv()/std::sqrt(1 - a.value()*a.value()));
}
inline Dual acos(const Dual& a) {
    return Dual(std::acos(a.value()),
                -a.deriv()/std::sqrt(1 - a.value()*a.value()));
}
inline Dual atan(const Dual& a) {
    return Dual(std::atan(a.value()),
                a.deriv()/(1 + a.value()*a.value()));
}
inline Dual atan2(const Dual& y, const Dual& x) {
    const double r2 = x.value()*x.value() + y.value()*y.value();
    return Dual(std::atan2(y.value(), x.value()),
                (x.value()*y.deriv() - y.value()*x.deriv())/r2);
}
inline Dual sqrt(const Dual& a) {
    const double s = std::sqrt(a.value());
    return Dual(s, a.deriv()/(2*s));
}
inline Dual exp(const Dual& a) {
    const double e = std::exp(a.value());
    return Dual(e, e*a.deriv());
}
inline Dual log(const Dual& a)
{   return Dual(std::log(a.value()), a.deriv()/a.value()); }
inline Dual pow(const Dual& a, const Dual& b)
{   return exp(b*log(a)); }
inline Dual pow(const Dual& a, double b) {
    return Dual(std::pow(a.value(), b),
                b*std::pow(a.value(), b-1)*a.deriv());
}
inline Dual abs(const Dual& a)
{   return a.value() < 0 ? -a : a; }
inline Dual fabs(const Dual& a) {return abs(a);}
inline Dual tanh(const Dual& a) {
    const double t = std::tanh(a.value());
    return Dual(t, (1 - t*t)*a.deriv());
}
// Optional (see SimTK::minOf()); chosen by value.
inline Dual fmin(const Dual& a, const Dual& b)
{   return b.value() < a.value() ? b : a; }
inline Dual fmax(const Dual& a, const Dual& b)
{   return a.value() < b.value() ? b : a; }

inline std::ostream& operator<<(std::ostream& o, const Dual& a)
{   return o << a.value() << "+" << a.deriv() << "e"; }

} // namespace SimTKDualTest

namespace SimTK {
inline bool isNaN(const SimTKDualTest::Dual& x)
{   return std::isnan(x.value()) || std::isnan(x.deriv()); }
inline bool isFinite(const SimTKDualTest::Dual& x)
{   return std::isfinite(x.value()) && std::isfinite(x.deriv()); }
inline bool isInf(const SimTKDualTest::Dual& x)
{   return std::isinf(x.value()) || std::isinf(x.deriv()); }
inline bool isNumericallyEqual(const SimTKDualTest::Dual& a,
                               const SimTKDualTest::Dual& b, double tol) {
    return isNumericallyEqual(a.value(), b.value(), tol)
        && isNumericallyEqual(a.deriv(), b.deriv(), tol);
}
} // namespace SimTK

SimTK_DEFINE_REAL_SCALAR_TRAITS(SimTKDualTest::Dual);

#include "SimTKcommon/SmallMatrix.h"

SimTK_DEFINE_REAL_SCALAR_MATRIX_OPERATORS(SimTKDualTest::Dual);

#include "Simbody.h"

// Evaluate a (Real) Function at Dual arguments with the chain rule, for
// CoordinateCoupler constraints.
namespace SimTK {
template <> struct FunctionEvaluator<SimTKDualTest::Dual> {
    using Dual = SimTKDualTest::Dual;
    static Vector values(const std::vector<Dual>& x) {
        Vector v((int)x.size());
        for (int i=0; i < (int)x.size(); ++i) v[i] = x[i].value();
        return v;
    }
    // The derivative of the given partial derivative along x's direction.
    static Real directional(const Function& f, std::vector<int> components,
                            const Vector& v, const std::vector<Dual>& x) {
        components.push_back(0);
        Real d = 0;
        for (int i=0; i < (int)x.size(); ++i) {
            components.back() = i;
            d += f.calcDerivative(components, v) * x[i].deriv();
        }
        return d;
    }
    static Dual calcValue(const Function& f, const std::vector<Dual>& x) {
        const Vector v = values(x);
        return Dual(f.calcValue(v), directional(f, {}, v, x));
    }
    static Dual calcDerivative(const Function& f,
                               const std::vector<int>& derivComponents,
                               const std::vector<Dual>& x) {
        const Vector v = values(x);
        return Dual(f.calcDerivative(derivComponents, v),
                    directional(f, derivComponents, v, x));
    }
};
} // namespace SimTK

#include "simbody/internal/tree/MultibodyScalarImpl.h"
#include "SimTKcommon/Testing.h"

using namespace SimTK;
using SimTKDualTest::Dual;

// Instantiate everything so we catch compilation problems.
SimTK_INSTANTIATE_MULTIBODY_SCALAR(Dual);

namespace {

const Vec3 Gravity(0.3, -9.8, 0.5);

MassProperties randMassProperties() {
    const Real  mass = 1 + std::abs(Test::randReal());
    const Vec3  com  = Test::randVec3();
    const Vec3  halfLengths = Vec3(1.5) + Test::randVec3();
    return MassProperties(mass, com,
        UnitInertia::brick(halfLengths).shiftFromCentroid(com));
}

// A multibody system with pin, slider, planar, and weld mobilizers (some
// reversed) connected with random inboard and outboard frames. parents[i] is
// the index of the parent of body i+1.
// Add a mobilized body with the named mobilizer type to parent.
void addMobilizedBody(const std::string& kind, MobilizedBody& parent,
                      const Transform& X_PF, const Body& body,
                      const Transform& X_BM, MobilizedBody::Direction dir) {
    if      (kind == "Pin")       MobilizedBody::Pin(parent, X_PF, body, X_BM, dir);
    else if (kind == "Slider")    MobilizedBody::Slider(parent, X_PF, body, X_BM, dir);
    else if (kind == "Planar")    MobilizedBody::Planar(parent, X_PF, body, X_BM, dir);
    else if (kind == "Weld")      MobilizedBody::Weld(parent, X_PF, body, X_BM);
    else if (kind == "Gimbal")    MobilizedBody::Gimbal(parent, X_PF, body, X_BM, dir);
    else if (kind == "Ball")      MobilizedBody::Ball(parent, X_PF, body, X_BM, dir);
    else if (kind == "Universal") MobilizedBody::Universal(parent, X_PF, body, X_BM, dir);
    else if (kind == "Cylinder")  MobilizedBody::Cylinder(parent, X_PF, body, X_BM, dir);
    else if (kind == "Screw")     MobilizedBody::Screw(parent, X_PF, body, X_BM, 0.3, dir);
    else if (kind == "Translation")
        MobilizedBody::Translation(parent, X_PF, body, X_BM, dir);
    else if (kind == "BendStretch")
        MobilizedBody::BendStretch(parent, X_PF, body, X_BM, dir);
    else if (kind == "SphericalCoords")
        MobilizedBody::SphericalCoords(parent, X_PF, body, X_BM, 0.2, true,
                                       -0.4, false, XAxis, true, dir);
    else if (kind == "CantileverFreeBeam")
        MobilizedBody::CantileverFreeBeam(parent, X_PF, body, X_BM, 1.7, dir);
    else if (kind == "Ellipsoid")
        MobilizedBody::Ellipsoid(parent, X_PF, body, X_BM,
                                 Vec3(0.6, 0.4, 0.3), dir);
    else if (kind == "EllipsoidMirrored")
        MobilizedBody::Ellipsoid(parent, X_PF, body, X_BM,
                                 Vec3(0.5, 0.7, 0.2), YAxis, dir);
    else if (kind == "LineOrientation")
        MobilizedBody::LineOrientation(parent, X_PF, body, X_BM, dir);
    else if (kind == "Free")      MobilizedBody::Free(parent, X_PF, body, X_BM, dir);
    else if (kind == "FreeLine")  MobilizedBody::FreeLine(parent, X_PF, body, X_BM, dir);
    else if (kind == "Bushing")   MobilizedBody::Bushing(parent, X_PF, body, X_BM, dir);
    else if (kind == "FunctionBased") {
        // Two mobilities, with the default axes; constant functions (of no
        // q's) are allowed.
        Vector poly(3); poly[0] = 0.4; poly[1] = -0.3; poly[2] = 0.2;
        Vector lin2(3); lin2[0] = 0.5; lin2[1] = -0.7; lin2[2] = 0.1;
        Vector lin1(2); lin1[0] = 1.2; lin1[1] = -0.05;
        const std::vector<const Function*> functions{
            new Function::Sinusoid(0.8, 1.3, 0.2), new Function::Polynomial(poly),
            new Function::Constant(0.3, 0), new Function::Linear(lin1),
            new Function::Constant(-0.2, 0), new Function::Linear(lin2)};
        const std::vector<std::vector<int>> coordIndices{
            {0}, {1}, {}, {0}, {}, {0, 1}};
        MobilizedBody::FunctionBased(parent, X_PF, body, X_BM, 2, functions,
                                     coordIndices, dir);
    } else if (kind == "FunctionBasedAxes") {
        // Three mobilities, with non-orthogonal axes; a rotation is a
        // function of two q's.
        Vector poly(3); poly[0] = -0.6; poly[1] = 0.9; poly[2] = 0.1;
        Vector lin2(3); lin2[0] = 0.6; lin2[1] = 0.3; lin2[2] = -0.1;
        Vector lin1(2); lin1[0] = 0.7; lin1[1] = 0.2;
        const std::vector<const Function*> functions{
            new Function::Linear(lin2), new Function::Polynomial(poly),
            new Function::Sinusoid(1.1, 0.7, -0.3), new Function::Linear(lin1),
            new Function::Sinusoid(0.5, 2.0, 0.4), new Function::Polynomial(poly)};
        const std::vector<std::vector<int>> coordIndices{
            {0, 2}, {1}, {2}, {1}, {0}, {2}};
        const std::vector<Vec3> axes{Vec3(1, 0.2, 0), Vec3(0.1, 1, 0.3),
            Vec3(0, -0.2, 1), Vec3(1, 0, 0.4), Vec3(0.3, 1, 0), Vec3(0, 0.1, 1)};
        MobilizedBody::FunctionBased(parent, X_PF, body, X_BM, 3, functions,
                                     coordIndices, axes, dir);
    }
    else if (kind == "FunctionBasedConstantRotation") {
        // A fixed 90 degree rotation about x, then a rotation about y by q0:
        // the second axis is z in F (the H_FM of a constant rotation).
        const std::vector<const Function*> functions{
            new Function::Constant(Pi/2, 0), new Function::Linear(Vector(Vec2(1, 0))),
            new Function::Constant(0, 0), new Function::Constant(0, 0),
            new Function::Constant(0, 0), new Function::Constant(0, 0)};
        const std::vector<std::vector<int>> coordIndices{
            {}, {0}, {}, {}, {}, {}};
        MobilizedBody::FunctionBased(parent, X_PF, body, X_BM, 1, functions,
                                     coordIndices, dir);
    } else if (kind == "FunctionBasedSwappedCoordinates") {
        // A rotation about x by q1, then about y by q0 (the HDot_FM of
        // rotations that don't depend on the q's in order).
        const std::vector<const Function*> functions{
            new Function::Linear(Vector(Vec2(1, 0))),
            new Function::Linear(Vector(Vec2(1, 0))),
            new Function::Constant(0, 0), new Function::Constant(0, 0),
            new Function::Constant(0, 0), new Function::Constant(0, 0)};
        const std::vector<std::vector<int>> coordIndices{
            {1}, {0}, {}, {}, {}, {}};
        MobilizedBody::FunctionBased(parent, X_PF, body, X_BM, 2, functions,
                                     coordIndices, dir);
    }
    else if (kind == "FunctionBasedRepeatedCoordinate") {
        // Functions of (q0, q0): f(x, y) = x + y is 2 q0, whose partial is 2.
        const std::vector<const Function*> functions{
            new Function::Constant(0.2, 0),
            new Function::Linear(Vector(Vec3(1, 1, 0))),
            new Function::Constant(0, 0),
            new Function::Linear(Vector(Vec3(0.5, 0.5, 0.1))),
            new Function::Constant(0, 0), new Function::Constant(0, 0)};
        const std::vector<std::vector<int>> coordIndices{
            {}, {0, 0}, {}, {0, 0}, {}, {}};
        MobilizedBody::FunctionBased(parent, X_PF, body, X_BM, 1, functions,
                                     coordIndices, dir);
    }
    else SimTK_ASSERT1_ALWAYS(false, "Unknown mobilizer type %s.", kind.c_str());
}

// The mobilizer types with scalar-type support, each of which is tested both
// forward and reversed.
const std::vector<std::string> SupportedMobilizers{
    "Pin", "Slider", "Planar", "Weld", "Gimbal", "Universal", "Cylinder",
    "Screw", "Translation", "BendStretch", "SphericalCoords",
    "CantileverFreeBeam", "Ball", "Ellipsoid", "EllipsoidMirrored",
    "LineOrientation", "Free", "FreeLine", "Bushing", "FunctionBased",
    "FunctionBasedAxes", "FunctionBasedConstantRotation",
    "FunctionBasedSwappedCoordinates", "FunctionBasedRepeatedCoordinate"};

struct TestSystem {
    MultibodySystem           system;
    SimbodyMatterSubsystem    matter;
    GeneralForceSubsystem     forces;
    Force::Gravity            gravity;
    Force::DiscreteForces     discreteForces;
    State                     state;

    // Body i+1 has parent parents[i] and, if kinds is given, mobilizer type
    // kinds[i].
    explicit TestSystem(const std::vector<int>& parents,
                        const std::vector<std::string>& kinds = {},
                        bool useEulerAngles = false)
    :   matter(system), forces(system),
        gravity(forces, matter, Gravity),
        discreteForces(forces, matter) {
        for (int i=0; i < (int)parents.size(); ++i) {
            MobilizedBody& parent =
                matter.updMobilizedBody(MobilizedBodyIndex(parents[i]));
            const Body::Rigid body(randMassProperties());
            const Transform X_PF = Test::randTransform();
            const Transform X_BM = Test::randTransform();
            if (!kinds.empty()) {
                addMobilizedBody(kinds[i], parent, X_PF, body, X_BM,
                    (i % 2) ? MobilizedBody::Reverse : MobilizedBody::Forward);
                continue;
            }
            const MobilizedBody::Direction dir = (i % 4 == 1)
                ? MobilizedBody::Reverse : MobilizedBody::Forward;
            if      (i == 3 || i == 5)
                MobilizedBody::Planar(parent, X_PF, body, X_BM, dir);
            else if (i % 5 == 4) MobilizedBody::Weld  (parent, X_PF, body, X_BM);
            else if (i % 3 == 2) MobilizedBody::Slider(parent, X_PF, body, X_BM, dir);
            else                 MobilizedBody::Pin   (parent, X_PF, body, X_BM, dir);
        }
        state = system.realizeTopology();
        // Mobilizers that can use quaternions use Euler angles instead.
        matter.setUseEulerAngles(state, useEulerAngles);
        system.realizeModel(state);
        // Ellipsoid radii are Instance-stage state variables; change them
        // from their defaults.
        for (MobilizedBodyIndex b(1); b < matter.getNumBodies(); ++b) {
            const MobilizedBody& mobod = matter.getMobilizedBody(b);
            if (MobilizedBody::Ellipsoid::isInstanceOf(mobod)) {
                const auto& ellipsoid = MobilizedBody::Ellipsoid::downcast(mobod);
                ellipsoid.setRadii(state, 1.1*ellipsoid.getDefaultRadii());
            }
        }
        system.realize(state, Stage::Instance);
    }
};

// Gravity body forces for a State_, computed as Force::Gravity does.
// Force subsystems don't support other scalar types, so applied forces are
// computed by the caller.
template <class T>
std::vector<SpatialVec_<T>> calcGravityForces(const TestSystem& sys,
                                              const State_<T>& s) {
    const int nb = sys.matter.getNumBodies();
    std::vector<SpatialVec_<T>> F(nb, SpatialVec_<T>(Vec<3,T>(0), Vec<3,T>(0)));
    const Vec<3,T> g = Vec<3,T>(T(Gravity[0]), T(Gravity[1]), T(Gravity[2]));
    for (MobilizedBodyIndex b(1); b < nb; ++b) {
        const MobilizedBody& mobod = sys.matter.getMobilizedBody(b);
        const MassProperties& mp = mobod.getBodyMassProperties(sys.state);
        const Vec3& com = mp.getMassCenter();
        const Vec<3,T> p_BBc_G = mobod.getBodyTransform(s).R()
                               * Vec<3,T>(T(com[0]), T(com[1]), T(com[2]));
        const Vec<3,T> mg = T(mp.getMass()) * g;
        F[b] = SpatialVec_<T>(p_BBc_G % mg, mg);
    }
    return F;
}

Vector randVector(int n) {
    Vector v(n);
    for (int i=0; i < n; ++i) v[i] = Test::randReal();
    return v;
}
Vector_<SpatialVec> randSpatialVecs(int n) {
    Vector_<SpatialVec> v(n);
    for (int i=0; i < n; ++i) v[i] = Test::randSpatialVec();
    return v;
}

// Duals with the given values and derivatives.
std::vector<Dual> toDual(const Vector& v, const Vector& dv) {
    std::vector<Dual> d(v.size());
    for (int i=0; i < v.size(); ++i) d[i] = Dual(v[i], dv[i]);
    return d;
}
std::vector<SpatialVec_<Dual>> toDual(const Vector_<SpatialVec>& v,
                                      const Vector_<SpatialVec>& dv) {
    std::vector<SpatialVec_<Dual>> d(v.size());
    for (int i=0; i < v.size(); ++i)
        for (int k=0; k < 2; ++k) for (int j=0; j < 3; ++j)
            d[i][k][j] = Dual(v[i][k][j], dv[i][k][j]);
    return d;
}

// Flatten scalars, vectors, body poses, and spatial vectors.
template <class P>
void append(std::vector<P>& out, const P& x) {out.push_back(x);}
template <class P>
void append(std::vector<P>& out, const std::vector<P>& v)
{   out.insert(out.end(), v.begin(), v.end()); }
template <class P>
void append(std::vector<P>& out, const Transform_<P>& X) {
    for (int i=0; i < 3; ++i) for (int j=0; j < 3; ++j)
        out.push_back(X.R()[i][j]);
    for (int i=0; i < 3; ++i) out.push_back(X.p()[i]);
}
template <class P>
void append(std::vector<P>& out, const SpatialVec_<P>& V) {
    for (int k=0; k < 2; ++k) for (int i=0; i < 3; ++i)
        out.push_back(V[k][i]);
}
template <class P>
void append(std::vector<P>& out, const std::vector<SpatialVec_<P>>& V)
{   for (const auto& v : V) append(out, v); }
void append(std::vector<Real>& out, const Vector& v)
{   for (int i=0; i < v.size(); ++i) out.push_back(v[i]); }
void append(std::vector<Real>& out, const Vector_<SpatialVec>& V)
{   for (int i=0; i < V.size(); ++i) append(out, V[i]); }

void compareDualToSimbody(const std::vector<int>& parents,
                          const std::vector<std::string>& kinds = {},
                          bool useEulerAngles = false) {
    TestSystem sys(parents, kinds, useEulerAngles);
    const int nq = sys.state.getNQ(), nu = sys.state.getNU();
    const int nb = sys.matter.getNumBodies();

    // Simbody's results at the given inputs, flattened in the same order as
    // the State_ results below.
    auto simbody = [&](const Vector& q, const Vector& u, const Vector& f,
                       const Vector& knownUDot, const Vector& v,
                       const Vector_<SpatialVec>& F) {
        State s = sys.state;
        s.updQ() = q; s.updU() = u;
        sys.discreteForces.setAllMobilityForces(s, f);
        sys.system.realize(s, Stage::Acceleration);
        std::vector<Real> out;
        for (MobilizedBodyIndex b(0); b < nb; ++b) {
            const MobilizedBody& mobod = sys.matter.getMobilizedBody(b);
            append(out, mobod.getBodyTransform(s));
            append(out, mobod.getBodyVelocity(s));
            append(out, mobod.getBodyAcceleration(s));
        }
        append(out, s.getUDot());
        append(out, s.getQErr());
        Vector residual, Mv, MinvV, JtF;
        Vector_<SpatialVec> Jv;
        sys.matter.calcResidualForceIgnoringConstraints(s,
            sys.system.getMobilityForces(s, Stage::Dynamics),
            sys.system.getRigidBodyForces(s, Stage::Dynamics),
            knownUDot, residual);
        sys.matter.multiplyByM(s, v, Mv);
        sys.matter.multiplyByMInv(s, v, MinvV);
        sys.matter.multiplyBySystemJacobian(s, v, Jv);
        sys.matter.multiplyBySystemJacobianTranspose(s, F, JtF);
        append(out, residual); append(out, Mv); append(out, MinvV);
        append(out, Jv); append(out, JtF);
        append(out, sys.matter.calcKineticEnergy(s));
        return out;
    };

    // The same results computed with Duals.
    State_<Dual> sx = sys.system.createState<Dual>(sys.state);
    SimTK_TEST(sx.getNQ() == nq && sx.getNU() == nu);
    auto dual = [&](const std::vector<Dual>& q, const std::vector<Dual>& u,
                    const std::vector<Dual>& f,
                    const std::vector<Dual>& knownUDot,
                    const std::vector<Dual>& v,
                    const std::vector<SpatialVec_<Dual>>& F) {
        sx.setQ(q); sx.setU(u);
        SimTK_TEST(sx.getSystemStage() <= Stage::Time);
        sys.system.realize(sx, Stage::Velocity);
        SimTK_TEST(sx.getSystemStage() == Stage::Velocity);
        const std::vector<SpatialVec_<Dual>> gravity = calcGravityForces(sys, sx);
        std::vector<Dual> udot, residual, Mv, MinvV, JtF;
        std::vector<SpatialVec_<Dual>> A_GB, Jv;
        sys.matter.calcAccelerationIgnoringConstraints(sx, f, gravity, 
                                                       udot, A_GB);
        std::vector<Dual> out;
        for (MobilizedBodyIndex b(0); b < nb; ++b) {
            const MobilizedBody& mobod = sys.matter.getMobilizedBody(b);
            append(out, mobod.getBodyTransform(sx));
            append(out, mobod.getBodyVelocity(sx));
            append(out, A_GB[b]);
        }
        append(out, udot);
        append(out, sx.getQErr());
        sys.matter.calcResidualForceIgnoringConstraints(sx, f, gravity,
                                                        knownUDot, residual);
        sys.matter.multiplyByM(sx, v, Mv);
        sys.matter.multiplyByMInv(sx, v, MinvV);
        sys.matter.multiplyBySystemJacobian(sx, v, Jv);
        sys.matter.multiplyBySystemJacobianTranspose(sx, F, JtF);
        append(out, residual); append(out, Mv); append(out, MinvV);
        append(out, Jv); append(out, JtF);
        append(out, sys.matter.calcKineticEnergy(sx));
        return out;
    };

    for (int trial=0; trial < 5; ++trial) {
        // A random point and a random direction for all the inputs.
        const Vector q = randVector(nq), u = randVector(nu),
                     f = 10*randVector(nu), knownUDot = randVector(nu),
                     v = randVector(nu);
        const Vector_<SpatialVec> F = randSpatialVecs(nb);
        const Vector dq = randVector(nq), du = randVector(nu),
                     df = randVector(nu), dknownUDot = randVector(nu),
                     dv = randVector(nu);
        const Vector_<SpatialVec> dF = randSpatialVecs(nb);

        const std::vector<Dual> y = dual(toDual(q, dq), toDual(u, du),
            toDual(f, df), toDual(knownUDot, dknownUDot), toDual(v, dv),
            toDual(F, dF));

        const Real h = 1e-6;
        const std::vector<Real> y0 = simbody(q, u, f, knownUDot, v, F);
        const std::vector<Real> yp = simbody(q + h*dq, u + h*du, f + h*df,
            knownUDot + h*dknownUDot, v + h*dv, F + h*dF);
        const std::vector<Real> ym = simbody(q - h*dq, u - h*du, f - h*df,
            knownUDot - h*dknownUDot, v - h*dv, F - h*dF);

        // The values match to roundoff, but not exactly: for mobilizers with
        // more than 3 dofs, other scalar types invert the articulated body
        // inertia's D matrix by Cholesky factorization instead of LAPACK.
        SimTK_TEST(y.size() == y0.size());
        for (size_t i=0; i < y0.size(); ++i) {
            SimTK_TEST_EQ_TOL(y[i].value(), y0[i], 1e-12);
            SimTK_TEST_EQ_TOL(y[i].deriv(), (yp[i] - ym[i])/(2*h), 1e-6);
        }
    }
}

// Body i+1 has parent parents[i].
const std::vector<int> Chain{0, 1, 2, 3, 4, 5, 6, 7};
const std::vector<int> Tree{0, 1, 1, 0, 4, 2, 2, 5, 3};

//==============================================================================
//                                CONSTRAINTS
//==============================================================================
// A coupling function like the one OpenSim's CoordinateCouplerConstraint
// creates, f(x) = s*g(x0, x1) - x2, with derivatives of all orders:
// g = a sin(b x0) + c x0 x1 + d x1^2.
class CouplerTestFunction : public Function {
public:
    Real calcValue(const Vector& x) const override {
        return a*std::sin(b*x[0]) + c*x[0]*x[1] + d*x[1]*x[1] - x[2];
    }
    Real calcDerivative(const Array_<int>& components,
                        const Vector& x) const override {
        int n[3] = {0, 0, 0};
        for (int i : components) ++n[i];
        if (n[2]) return n[2] == 1 && n[0] + n[1] == 0 ? -1 : 0;
        Real result = 0;
        if (n[1] == 0) // a sin(b x0)
            result += a*std::pow(b, n[0])*std::sin(b*x[0] + n[0]*Pi/2);
        if (n[0] <= 1 && n[1] <= 1) // c x0 x1
            result += c*(n[0] ? 1 : x[0])*(n[1] ? 1 : x[1]);
        if (n[0] == 0 && n[1] <= 2) // d x1^2
            result += n[1] == 0 ? d*x[1]*x[1] : n[1] == 1 ? 2*d*x[1] : 2*d;
        return result;
    }
    int getArgumentSize() const override {return 3;}
    int getMaxDerivativeOrder() const override {return 10;}
private:
    Real a = 0.7, b = 1.3, c = -0.4, d = 0.25;
};

// A tree of pin, slider, and planar bodies with each of the supported
// constraint types. Their Ancestors (the frames the constraint equations are
// written in) are Ground, one of the constrained bodies, and a body that isn't
// constrained. A CoordinateCoupler constrains q's instead of bodies. A
// disabled constraint of an unsupported type is ignored.
struct ConstraintTestSystem {
    MultibodySystem           system;
    SimbodyMatterSubsystem    matter;
    State                     state;

    ConstraintTestSystem() : matter(system) {
        const auto rigid = [] {return Body::Rigid(randMassProperties());};
        const auto randT = [] {return Test::randTransform();};
        const auto randP = [] {return Test::randVec3();};
        const auto randN = [] {return UnitVec3(Test::randVec3());};
        MobilizedBody::Pin    b1(matter.Ground(), randT(), rigid(), randT());
        MobilizedBody::Slider b2(b1, randT(), rigid(), randT());
        MobilizedBody::Planar b3(b1, randT(), rigid(), randT());
        MobilizedBody::Pin    b4(b2, randT(), rigid(), randT(),
                                 MobilizedBody::Reverse);
        MobilizedBody::Pin    b5(b3, randT(), rigid(), randT());
        MobilizedBody::Planar b6(matter.Ground(), randT(), rigid(), randT());
        MobilizedBody::Slider b7(b6, randT(), rigid(), randT(),
                                 MobilizedBody::Reverse);
        MobilizedBody::Pin    b8(b4, randT(), rigid(), randT());

        Constraint::Ball(b4, randP(), b5, randP());             // Ancestor b1
        Constraint::Weld(b1, randT(), b8, randT());             // b1
        Constraint::Rod(b7, randP(), b5, randP(), 1.5);         // Ground
        Constraint::PointInPlane(b3, randN(), 0.3, b5, randP());// b3
        Constraint::PointOnLine(b6, randN(), randP(), b7, randP()); // b6
        Constraint::ConstantAngle(b2, randN(), b3, randN(), 1); // b1
        Constraint::NoSlip1D(b1, randP(), randN(), b2, b3);     // b1
        Constraint::NoSlip1D(matter.Ground(), randP(), randN(),
                             b6, b1);                           // Ground
        // Couples one of the Planar's q's and two other mobilizers' q's.
        Constraint::CoordinateCoupler(matter, new CouplerTestFunction,
            std::vector<MobilizedBodyIndex>{b3, b2, b5},
            std::vector<MobilizerQIndex>{MobilizerQIndex(2), MobilizerQIndex(0),
                                         MobilizerQIndex(0)});
        Constraint::ConstantSpeed lock(b2, 0.);
        lock.setDisabledByDefault(true);

        state = system.realizeTopology();
        system.realize(state, Stage::Instance);
    }
};

// The constraint errors at each level, and the constraint forces for
// multipliers lambda, computed with Duals, must equal Simbody's, and their
// derivatives must match central differences.
void compareConstraintsDualToSimbody() {
    ConstraintTestSystem sys;
    const int nq = sys.state.getNQ(), nu = sys.state.getNU();
    const int m = sys.state.getNUDotErr();
    SimTK_TEST(sys.state.getNQErr() == 15 && sys.state.getNUErr() == 17 
               && m == 17);

    auto simbody = [&](const Vector& q, const Vector& u, const Vector& udot,
                       const Vector& lambda) {
        State s = sys.state;
        s.updQ() = q; s.updU() = u;
        sys.system.realize(s, Stage::Velocity);
        std::vector<Real> out;
        append(out, s.getQErr());
        append(out, s.getUErr());
        Vector pvaerr, bias, mobilityForces, GtLambda;
        Vector_<SpatialVec> bodyForces;
        sys.matter.calcConstraintAccelerationErrors(s, udot, pvaerr);
        sys.matter.calcConstraintAccelerationErrors(s, Vector(), bias);
        sys.matter.calcConstraintForcesFromMultipliers(s, lambda, bodyForces,
                                                       mobilityForces);
        sys.matter.multiplyByGTranspose(s, lambda, GtLambda);
        append(out, pvaerr); append(out, bias);
        append(out, bodyForces); append(out, mobilityForces);
        append(out, GtLambda);
        return out;
    };

    State_<Dual> sx = sys.system.createState<Dual>(sys.state);
    SimTK_TEST(sx.getNQErr() == sys.state.getNQErr()
               && sx.getNUErr() == sys.state.getNUErr());
    auto dual = [&](const std::vector<Dual>& q, const std::vector<Dual>& u,
                    const std::vector<Dual>& udot,
                    const std::vector<Dual>& lambda) {
        sx.setQ(q); sx.setU(u);
        SimTK_TEST_MUST_THROW(sx.getQErr());
        sys.system.realize(sx, Stage::Position);
        SimTK_TEST_MUST_THROW(sx.getUErr());
        sys.system.realize(sx, Stage::Velocity);
        std::vector<Dual> out;
        append(out, sx.getQErr());
        append(out, sx.getUErr());
        std::vector<Dual> pvaerr, bias, mobilityForces, GtLambda;
        std::vector<SpatialVec_<Dual>> bodyForces;
        sys.matter.calcConstraintAccelerationErrors(sx, udot, pvaerr);
        sys.matter.calcConstraintAccelerationErrors(sx, {}, bias);
        sys.matter.calcConstraintForcesFromMultipliers(sx, lambda, bodyForces,
                                                       mobilityForces);
        sys.matter.multiplyByGTranspose(sx, lambda, GtLambda);
        append(out, pvaerr); append(out, bias);
        append(out, bodyForces); append(out, mobilityForces);
        append(out, GtLambda);
        return out;
    };

    for (int trial=0; trial < 5; ++trial) {
        const Vector q = randVector(nq), u = randVector(nu),
                     udot = randVector(nu), lambda = randVector(m);
        const Vector dq = randVector(nq), du = randVector(nu),
                     dudot = randVector(nu), dlambda = randVector(m);
        const std::vector<Dual> y = dual(toDual(q, dq), toDual(u, du),
            toDual(udot, dudot), toDual(lambda, dlambda));
        const Real h = 1e-6;
        const std::vector<Real> y0 = simbody(q, u, udot, lambda);
        const std::vector<Real> yp = simbody(q + h*dq, u + h*du,
            udot + h*dudot, lambda + h*dlambda);
        const std::vector<Real> ym = simbody(q - h*dq, u - h*du,
            udot - h*dudot, lambda - h*dlambda);
        // The values match to roundoff, but not exactly: for mobilizers with
        // more than 3 dofs, other scalar types invert the articulated body
        // inertia's D matrix by Cholesky factorization instead of LAPACK.
        SimTK_TEST(y.size() == y0.size());
        for (size_t i=0; i < y0.size(); ++i) {
            SimTK_TEST_EQ_TOL(y[i].value(), y0[i], 1e-12);
            SimTK_TEST_EQ_TOL(y[i].deriv(), (yp[i] - ym[i])/(2*h), 1e-6);
        }
    }

    // Wrong numbers of multipliers or udots are errors.
    std::vector<Dual> f;
    std::vector<SpatialVec_<Dual>> F;
    SimTK_TEST_MUST_THROW(sys.matter.calcConstraintForcesFromMultipliers(
        sx, std::vector<Dual>(m-1), F, f));
    SimTK_TEST_MUST_THROW(sys.matter.calcConstraintAccelerationErrors(
        sx, std::vector<Dual>(nu+1), f));
}

} // anonymous namespace

// Check the mobilizers' kinematics by differentiation, independently of
// Simbody's Real results for H and HDot: with q's derivative set to qdot, the
// derivatives of the bodies' poses must be their velocities, and with u's
// derivative also set to udot, the derivatives of their velocities must be
// their accelerations.
void checkKinematicsByDifferentiation(const std::vector<int>& parents,
                                      const std::vector<std::string>& kinds,
                                      bool useEulerAngles) {
    TestSystem sys(parents, kinds, useEulerAngles);
    const int nq = sys.state.getNQ(), nu = sys.state.getNU();
    const int nb = sys.matter.getNumBodies();
    State_<Dual> sx = sys.system.createState<Dual>(sys.state);
    for (int trial=0; trial < 3; ++trial) {
        State s = sys.state;
        s.updQ() = randVector(nq); s.updU() = randVector(nu);
        sys.system.realize(s, Stage::Velocity);
        const Vector udot = randVector(nu);
        Vector_<SpatialVec> A_GB;
        sys.matter.calcBodyAccelerationFromUDot(s, udot, A_GB);

        sx.setQ(toDual(s.getQ(), s.getQDot()));
        sx.setU(toDual(s.getU(), udot));
        sys.system.realize(sx, Stage::Velocity);
        for (MobilizedBodyIndex b(1); b < nb; ++b) {
            const MobilizedBody& mobod = sys.matter.getMobilizedBody(b);
            const Transform_<Dual>& X_GB = mobod.getBodyTransform(sx);
            const SpatialVec_<Dual>& V_GB = mobod.getBodyVelocity(sx);
            const SpatialVec& V = mobod.getBodyVelocity(s);
            // d/dt R_GB = crossMat(w_GB) R_GB, and d/dt p_GB = v_GB.
            Mat33 R, RDot; Vec3 pDot;
            for (int i=0; i < 3; ++i) {
                pDot[i] = X_GB.p()[i].deriv();
                for (int j=0; j < 3; ++j) {
                    R(i,j) = X_GB.R().asMat33()(i,j).value();
                    RDot(i,j) = X_GB.R().asMat33()(i,j).deriv();
                }
            }
            SimTK_TEST_EQ_TOL(RDot, crossMat(V[0])*R, 1e-10);
            SimTK_TEST_EQ_TOL(pDot, V[1], 1e-10);
            for (int k=0; k < 2; ++k)
                for (int i=0; i < 3; ++i)
                    SimTK_TEST_EQ_TOL(V_GB[k][i].deriv(), A_GB[b][k][i],
                                      1e-10);
        }
    }
}

void testChain() {compareDualToSimbody(Chain);}
void testTree()  {compareDualToSimbody(Tree);}

// Each supported mobilizer type, forward and reversed, in a tree.
void testMobilizers() {
    std::vector<std::string> kinds;
    for (const std::string& kind : SupportedMobilizers) {
        kinds.push_back(kind); kinds.push_back(kind);
    }
    std::vector<int> parents;
    for (int i=0; i < (int)kinds.size(); ++i) parents.push_back(i/2);
    compareDualToSimbody(parents, kinds);
    compareDualToSimbody(parents, kinds, true); // Euler angles
    checkKinematicsByDifferentiation(parents, kinds, false);
    checkKinematicsByDifferentiation(parents, kinds, true);
}

// Stage tracking, copying, and misuse.
void testStages() {
    TestSystem sys(Chain);
    State_<Dual> sx = sys.system.createState<Dual>(sys.state);
    SimTK_TEST(sx.getSystemStage() == Stage::Model);
    // Operators check the stage.
    std::vector<Dual> Mv;
    SimTK_TEST_MUST_THROW(sys.matter.multiplyByM(sx, sx.getU(), Mv));
    SimTK_TEST_MUST_THROW(sys.matter.getMobilizedBody(MobilizedBodyIndex(1))
                              .getBodyTransform(sx));
    // Realizing Instance creates the matter subsystem's cache entry.
    sys.system.realize(sx, Stage::Instance);
    SimTK_TEST(sx.getSystemStage() == Stage::Instance);
    SimTK_TEST(sx.getNumCacheEntries(sys.matter.getMySubsystemIndex()) == 1);
    SimTK_TEST_MUST_THROW(sys.matter.multiplyByM(sx, sx.getU(), Mv));
    sys.system.realize(sx, Stage::Position);
    SimTK_TEST(sx.getSystemStage() == Stage::Position);
    sys.matter.multiplyByM(sx, sx.getU(), Mv);
    SimTK_TEST_MUST_THROW(sys.matter.calcKineticEnergy(sx));
    // The forces (the enabled DiscreteForces) can be realized at
    // Stage::Dynamics, but the accelerations come from the operators.
    sys.system.realize(sx, Stage::Dynamics);
    SimTK_TEST(sx.getSystemStage() == Stage::Dynamics);
    SimTK_TEST_MUST_THROW(sys.system.realize(sx, Stage::Acceleration));
    // Realizing a lower stage doesn't undo a higher one.
    sys.system.realize(sx);
    SimTK_TEST(sx.getSystemStage() == Stage::Dynamics);
    // Changing u invalidates Velocity, q Position, and time Time; the
    // matter subsystem's cache entry is kept.
    sx.updU();
    SimTK_TEST(sx.getSystemStage() == Stage::Position);
    sys.system.realize(sx);
    sx.updQ();
    SimTK_TEST(sx.getSystemStage() == Stage::Time);
    sx.setTime(Dual(1));
    SimTK_TEST(sx.getSystemStage() == Stage::Instance);
    sys.matter.realizePositionKinematics(sx);
    SimTK_TEST(sx.getSystemStage() == Stage::Position);
    SimTK_TEST(sx.getNumCacheEntries(sys.matter.getMySubsystemIndex()) == 1);
    // Copies are independent.
    sys.system.realize(sx);
    State_<Dual> copy(sx);
    SimTK_TEST(copy.getSystemStage() == Stage::Velocity);
    copy.updQ()[0] = Dual(1.5, 1);
    SimTK_TEST(copy.getSystemStage() == Stage::Time);
    SimTK_TEST(sx.getSystemStage() == Stage::Velocity);
    SimTK_TEST(sx.getQ()[0].value() != 1.5);
    sys.system.realize(copy);
    const MobilizedBody& body1 = 
        sys.matter.getMobilizedBody(MobilizedBodyIndex(1));
    SimTK_TEST(body1.getBodyTransform(copy).p()[0].value()
               != body1.getBodyTransform(sx).p()[0].value());
    // Initial time, q, and u come from the State.
    State s = sys.state;
    s.updQ()[2] = 0.25;
    s.setTime(3);
    const State_<Dual> fromS = sys.system.createState<Dual>(s);
    SimTK_TEST_EQ(fromS.getQ()[2].value(), 0.25);
    SimTK_TEST_EQ(fromS.getTime().value(), 3.);
    // A State_ can't be used with a different system, even an
    // identical one, and even before it's been realized.
    TestSystem other(Chain);
    SimTK_TEST_MUST_THROW(other.system.realize(sx));
    SimTK_TEST_MUST_THROW(other.matter.calcKineticEnergy(sx));
    State_<Dual> fresh = sys.system.createState<Dual>(sys.state);
    SimTK_TEST_MUST_THROW(other.system.realize(fresh, Stage::Instance));
    SimTK_TEST(fresh.getSystemStage() == Stage::Model);
    // The variables' lengths are fixed by the system.
    SimTK_TEST(fresh.updQ().size() == sys.state.getNQ());
    SimTK_TEST_MUST_THROW(fresh.setQ(std::vector<Dual>(sys.state.getNQ()-1)));
    SimTK_TEST_MUST_THROW(fresh.setU(std::vector<Dual>(sys.state.getNU()+1)));
    fresh.setQ(std::vector<Dual>(sys.state.getNQ(), Dual(0.1)));
    sys.system.realize(fresh);
    SimTK_TEST(fresh.getSystemStage() == Stage::Velocity);
    // A system can't create a State_ from another system's (Real)
    // State, even an identical system's.
    SimTK_TEST_MUST_THROW(other.system.createState<Dual>(sys.state));
    // Nor can it realize one constructed directly from that State (which
    // only checks the topology version and number of subsystems).
    State_<Dual> direct(other.system, sys.state);
    SimTK_TEST_MUST_THROW(other.system.realize(direct, Stage::Instance));
    SimTK_TEST(direct.getSystemStage() == Stage::Model);
    State_<Dual> own(sys.system, sys.state);
    sys.system.realize(own);
    SimTK_TEST(own.getSystemStage() == Stage::Velocity);
    // After the topology changes, neither old States nor State_ objects can be
    // used, including for direct queries of the matter subsystem and bodies.
    const MobilizedBody& last = sys.matter.getMobilizedBody(
        MobilizedBodyIndex(sys.matter.getNumBodies() - 1));
    MobilizedBody::Pin added(sys.matter.updMobilizedBody(last.getMobilizedBodyIndex()),
        Body::Rigid(MassProperties(1, Vec3(0), Inertia(1))));
    SimTK_TEST_MUST_THROW(added.getBodyTransform(fresh));
    SimTK_TEST_MUST_THROW(last.getBodyTransform(fresh));
    SimTK_TEST_MUST_THROW(sys.matter.calcKineticEnergy(fresh));
    State newState = sys.system.realizeTopology();
    sys.system.realize(newState, Stage::Instance);
    SimTK_TEST_MUST_THROW(added.getBodyTransform(fresh));
    SimTK_TEST_MUST_THROW(sys.system.realize(fresh));
    SimTK_TEST_MUST_THROW(sys.system.createState<Dual>(sys.state));
    State_<Dual> current = sys.system.createState<Dual>(newState);
    sys.system.realize(current);
    SimTK_TEST(std::isfinite(added.getBodyTransform(current).p()[0].value()));
}

// Realizing Stage::Dynamics computes the applied forces of the force
// subsystems; disabled forces are ignored, and unsupported ones throw.
void testForceSubsystems() {
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    GeneralForceSubsystem forces(system);
    const Body::Rigid body(MassProperties(1, Vec3(0, -1, 0), Inertia(1)));
    MobilizedBody::Pin pin(matter.Ground(), body);
    MobilizedBody::Slider slider(pin, body);
    Force::Gravity gravity(forces, matter, -YAxis, 9.8);
    gravity.setDisabledByDefault(true);
    State state = system.realizeTopology();
    system.realize(state, Stage::Instance);

    State_<Dual> sx = system.createState<Dual>(state);
    sx.setQ(std::vector<Dual>{Dual(0.3, 1), Dual(-0.2)});
    sx.setU(std::vector<Dual>{Dual(0.5), Dual(0.1)});
    system.realize(sx);
    SimTK_TEST(sx.getSystemStage() == Stage::Velocity);
    SimTK_TEST_MUST_THROW(system.getRigidBodyForces(sx));
    system.realize(sx, Stage::Dynamics);
    SimTK_TEST(sx.getSystemStage() == Stage::Dynamics);
    const std::vector<SpatialVec_<Dual>>& F = system.getRigidBodyForces(sx);
    const std::vector<Dual>& f = system.getMobilityForces(sx);
    SimTK_TEST((int)F.size() == matter.getNumBodies() && (int)f.size() == 2);
    for (const SpatialVec_<Dual>& Fb : F)
        for (int k=0; k < 2; ++k)
            for (int i=0; i < 3; ++i) SimTK_TEST(Fb[k][i].value() == 0);
    for (const Dual& fi : f) SimTK_TEST(fi.value() == 0);
    // Accelerations come from the dynamics operators, not realization.
    SimTK_TEST_MUST_THROW(system.realize(sx, Stage::Acceleration));
    // Changing u or z invalidates Stage::Dynamics.
    sx.updU();
    SimTK_TEST(sx.getSystemStage() == Stage::Position);
    system.realize(sx, Stage::Dynamics);
    sx.updZ();
    SimTK_TEST(sx.getSystemStage() == Stage::Velocity);

    // An enabled force of an unsupported type can be realized through
    // Stage::Velocity (it's ignored), but not Stage::Dynamics.
    Force::MobilityLinearStop stop(forces, slider, MobilizerQIndex(0), 100, 1,
                                   -1, 1);
    state = system.realizeTopology();
    system.realize(state, Stage::Instance);
    State_<Dual> enabled = system.createState<Dual>(state);
    system.realize(enabled);
    SimTK_TEST(enabled.getSystemStage() == Stage::Velocity);
    SimTK_TEST_MUST_THROW(system.realize(enabled, Stage::Dynamics));

    // A system without force subsystems has no applied forces.
    MultibodySystem bare;
    SimbodyMatterSubsystem bareMatter(bare);
    MobilizedBody::Pin(bareMatter.Ground(), body);
    State bareState = bare.realizeTopology();
    bare.realize(bareState, Stage::Instance);
    State_<Dual> bareSx = bare.createState<Dual>(bareState);
    bare.realize(bareSx, Stage::Dynamics);
    SimTK_TEST(bare.getMobilityForces(bareSx).size() == 1);

    // Other force subsystems aren't supported yet.
    MultibodySystem contact;
    SimbodyMatterSubsystem contactMatter(contact);
    MobilizedBody::Pin(contactMatter.Ground(), body);
    ContactTrackerSubsystem tracker(contact);
    CompliantContactSubsystem compliant(contact, tracker);
    // (A CompliantContactSubsystem isn't a GeneralForceSubsystem, and vice
    // versa.)
    SimTK_TEST(!GeneralForceSubsystem::isInstanceOf(compliant));
    SimTK_TEST(!CompliantContactSubsystem::isInstanceOf(forces));
    State contactState = contact.realizeTopology();
    contact.realize(contactState, Stage::Instance);
    State_<Dual> contactSx = contact.createState<Dual>(contactState);
    contact.realize(contactSx);
    SimTK_TEST_MUST_THROW(contact.realize(contactSx, Stage::Dynamics));
}

// Each supported force type's forces and potential energy match Real's, and
// their derivatives match central differences.
// Each force element's contribution for a State_<Dual> against
// Force::calcForceContribution() for the State, at random q, u (and z).
void checkForceContributions(const MultibodySystem& system,
                             const GeneralForceSubsystem& forces,
                             const State& state, State_<Dual>& sx) {
    State s = state;
    s.updQ() = randVector(s.getNQ());
    s.updU() = randVector(s.getNU());
    if (s.getNZ()) s.updZ() = randVector(s.getNZ());
    system.realize(s, Stage::Dynamics);
    sx.setQ(toDual(s.getQ(), Vector(s.getNQ(), 0.)));
    sx.setU(toDual(s.getU(), Vector(s.getNU(), 0.)));
    if (s.getNZ()) sx.setZ(toDual(s.getZ(), Vector(s.getNZ(), 0.)));
    system.realize(sx, Stage::Dynamics);
    for (ForceIndex i(0); i < forces.getNumForces(); ++i) {
        const Force& force = forces.getForce(i);
        Vector_<SpatialVec> F; Vector_<Vec3> particleForces; Vector f;
        force.calcForceContribution(s, F, particleForces, f);
        std::vector<SpatialVec_<Dual>> Fx; std::vector<Dual> fx;
        force.calcForceContribution(sx, Fx, fx);
        SimTK_TEST((int)Fx.size() == F.size() && (int)fx.size() == f.size());
        std::vector<Real> expected;
        std::vector<Dual> actual;
        append(expected, F); append(expected, f);
        append(actual, Fx); append(actual, fx);
        SimTK_TEST(actual.size() == expected.size());
        for (size_t k=0; k < expected.size(); ++k)
            SimTK_TEST_EQ_TOL(actual[k].value(), expected[k], 1e-12);
    }
}

void testForceElements() {
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    GeneralForceSubsystem forces(system);
    const Body::Rigid body(MassProperties(1.5, Vec3(0.1, -0.4, 0.2),
                                          UnitInertia(1.2, 1.1, 0.9)));
    MobilizedBody::Pin pin(matter.Ground(), Transform(Vec3(0, 0.5, 0)), body,
                           Transform(Vec3(0.2, 1, 0)));
    MobilizedBody::Slider slider(pin, Transform(Rotation(0.3, ZAxis)), body,
                                 Transform(Vec3(0, 0.6, 0)));
    MobilizedBody::Ball ball(slider, Transform(Vec3(0.1, -0.5, 0)), body,
                             Transform(Vec3(0, 0.7, 0.1)));
    MobilizedBody::Free free(matter.Ground(), Transform(Vec3(1, 0, 0)), body,
                             Transform());

    Force::Gravity gravity(forces, matter, -YAxis, 9.8, 0.3);
    gravity.setDefaultBodyIsExcluded(slider, true);
    Force::UniformGravity(forces, matter, Vec3(0.1, -2, 0.3), 0.5);
    Force::TwoPointLinearSpring(forces, pin, Vec3(0.1, 0, 0), free,
                                Vec3(0, 0.2, 0), 20, 0.4);
    Force::TwoPointLinearDamper(forces, ball, Vec3(0, 0.1, 0.2), free,
                                Vec3(0.3, 0, 0), 3);
    Force::TwoPointConstantForce(forces, matter.Ground(), Vec3(0, 2, 0), ball,
                                 Vec3(0.1, 0, 0), 2.5);
    Force::MobilityLinearSpring(forces, pin, MobilizerQIndex(0), 7, 0.2);
    Force::MobilityLinearSpring(forces, slider, MobilizerQIndex(0), 4, -0.1);
    Force::MobilityLinearDamper(forces, slider, MobilizerUIndex(0), 1.5);
    Force::MobilityConstantForce(forces, pin, MobilizerUIndex(0), 0.8);
    Force::MobilityDiscreteForce discrete(forces, slider, MobilizerUIndex(0));
    Force::DiscreteForces discreteForces(forces, matter);
    Force::ConstantForce(forces, free, Vec3(0, 0.3, 0), Vec3(1, -2, 0.5));
    Force::ConstantTorque(forces, ball, Vec3(0.2, 0.1, -0.3));
    Force::GlobalDamper(forces, matter, 0.2);
    Force::LinearBushing(forces, pin,
        Transform(Rotation(0.2, XAxis), Vec3(0.1, 0, 0)), free,
        Transform(Rotation(-0.3, YAxis), Vec3(0, 0.1, 0)),
        Vec6(10, 20, 30, 40, 50, 60), Vec6(1, 2, 3, 0.4, 0.5, 0.6));
    // Spheres on the free body against Ground, and on the ball against the
    // free body.
    SmoothSphereHalfSpaceForce contact1(forces);
    contact1.setParameters(100, 0.5, 0.8, 0.6, 0.2, 0.5, 1e-5, 300, 50);
    contact1.setContactSphereBody(free);
    contact1.setContactSphereLocationInBody(Vec3(0, -0.3, 0));
    contact1.setContactSphereRadius(0.8);
    contact1.setContactHalfSpaceBody(matter.Ground());
    contact1.setContactHalfSpaceFrame(Transform(Rotation(-0.5*Pi, ZAxis)));
    SmoothSphereHalfSpaceForce contact2(forces);
    contact2.setParameters(50, 1, 0.7, 0.5, 0.1, 0.4, 1e-5, 300, 50);
    contact2.setContactSphereBody(ball);
    contact2.setContactSphereLocationInBody(Vec3(0.1, 0.2, 0));
    contact2.setContactSphereRadius(3);
    contact2.setContactHalfSpaceBody(free);
    contact2.setContactHalfSpaceFrame(
        Transform(Rotation(0.4, YAxis), Vec3(0, 0.1, 0)));
    // A disabled force of an unsupported type is ignored.
    Force::MobilityLinearStop stop(forces, pin, MobilizerQIndex(0), 100, 1);
    stop.setDisabledByDefault(true);

    State state = system.realizeTopology();
    system.realize(state, Stage::Instance);
    discrete.setMobilityForce(state, -0.6);
    discreteForces.setOneMobilityForce(state, pin, MobilizerUIndex(0), 0.4);
    discreteForces.setOneBodyForce(state, free,
        SpatialVec(Vec3(0.1, 0.2, 0.3), Vec3(-1, 0.5, 2)));
    const int nq = state.getNQ(), nu = state.getNU();

    // Forces, mobility forces, and potential energy, from Real and Dual.
    auto real = [&](const Vector& q, const Vector& u) {
        State s = state;
        s.updQ() = q; s.updU() = u;
        system.realize(s, Stage::Acceleration);
        std::vector<Real> out;
        append(out, system.getRigidBodyForces(s, Stage::Dynamics));
        append(out, system.getMobilityForces(s, Stage::Dynamics));
        append(out, system.calcPotentialEnergy(s));
        append(out, s.getZDot());
        append(out, s.getQDot()); // with quaternions
        return out;
    };
    State_<Dual> sx = system.createState<Dual>(state);
    auto dual = [&](const std::vector<Dual>& q, const std::vector<Dual>& u) {
        sx.setQ(q); sx.setU(u);
        system.realize(sx, Stage::Dynamics);
        std::vector<Dual> out, zdot;
        append(out, system.getRigidBodyForces(sx));
        append(out, system.getMobilityForces(sx));
        append(out, system.calcPotentialEnergy(sx));
        system.calcForceZDot(sx, zdot);
        append(out, zdot);
        append(out, matter.getQDot(sx));
        return out;
    };

    for (int trial=0; trial < 3; ++trial) {
        const Vector q = randVector(nq), u = randVector(nu);
        const Vector dq = randVector(nq), du = randVector(nu);
        const std::vector<Dual> y = dual(toDual(q, dq), toDual(u, du));
        const std::vector<Real> y0 = real(q, u);
        const Real h = 1e-6;
        const std::vector<Real> yp = real(q + h*dq, u + h*du);
        const std::vector<Real> ym = real(q - h*dq, u - h*du);
        SimTK_TEST(y.size() == y0.size());
        for (size_t i=0; i < y0.size(); ++i) {
            SimTK_TEST_EQ_TOL(y[i].value(), y0[i], 1e-12);
            SimTK_TEST_EQ_TOL(y[i].deriv(), (yp[i] - ym[i])/(2*h), 1e-6);
        }
    }

    checkForceContributions(system, forces, state, sx);
}

// A user force: a nonlinear spring-damper between stations on two bodies, a
// mobility force from the pin's q and u, and a damping torque on the free
// body. One template, for the Real State (Force::Custom) and for the
// State_ (ScalarForce_), using the MobilizedBody helpers.
struct UserForce {
    MobilizedBody body1, body2, pin, free;
    Vec3 station1, station2;
    Real k, c, x0;
    // A z in the force subsystem (like an activation), with zdot = u - 2 z,
    // that scales a mobility force. Its index is set at Stage::Topology.
    const GeneralForceSubsystem* forces;
    std::shared_ptr<ZIndex> z = std::make_shared<ZIndex>();

    Real getZ(const State& state) const {return forces->getZ(state)[*z];}
    template <class T> T getZ(const State_<T>& state) const {
        return state.getZ()[state.getZStart(forces->getMySubsystemIndex())
                            + *z];
    }
    template <class S>
    auto calcZDot(const S& state) const
    {   return pin.getOneU(state, 0) - 2*getZ(state); }

    template <class S>
    auto calcPotentialEnergy(const S& state) const {
        const auto p1 = body1.findStationLocationInGround(state, station1);
        const auto p2 = body2.findStationLocationInGround(state, station2);
        const auto x = sqrt(dot(p2 - p1, p2 - p1)) - x0;
        return k*x*x*x*x/4 + 0.3*(1 - cos(pin.getOneQ(state, 0)));
    }
    template <class S, class BodyForces, class MobilityForces>
    void calcForce(const S& state, BodyForces& bodyForces,
                   MobilityForces& mobilityForces) const {
        const auto p1 = body1.findStationLocationInGround(state, station1);
        const auto p2 = body2.findStationLocationInGround(state, station2);
        const auto v1 = body1.findStationVelocityInGround(state, station1);
        const auto v2 = body2.findStationVelocityInGround(state, station2);
        const auto d = p2 - p1;
        const auto length = sqrt(dot(d, d));
        const auto e = d/length;
        const auto x = length - x0;
        const auto f = (k*x*x*x + c*dot(v2 - v1, e))*e; // on body 1
        body1.applyForceToBodyPoint(state, station1, f, bodyForces);
        body2.applyForceToBodyPoint(state, station2, -f, bodyForces);
        const auto q = pin.getOneQ(state, 0), u = pin.getOneU(state, 0);
        pin.applyOneMobilityForce(state, 0,
            -0.3*sin(q) - 0.5*u*u*u - 0.4*getZ(state), mobilityForces);
        const auto& V = free.getBodyVelocity(state);
        free.applyBodyTorque(state, -0.2*V[0], bodyForces);
        free.applyBodyForce(state, -0.1*V, bodyForces);
    }
};

class UserForceReal : public Force::Custom::Implementation {
public:
    explicit UserForceReal(const UserForce& force) : force(force) {}
    void calcForce(const State& state, Vector_<SpatialVec>& bodyForces,
                   Vector_<Vec3>&, Vector& mobilityForces) const override
    {   force.calcForce(state, bodyForces, mobilityForces); }
    Real calcPotentialEnergy(const State& state) const override
    {   return force.calcPotentialEnergy(state); }
    void realizeTopology(State& state) const override
    {   *force.z = force.forces->allocateZ(state, Vector(1, 0.)); }
    void realizeAcceleration(const State& state) const override
    {   force.forces->updZDot(state)[*force.z] = force.calcZDot(state); }
private:
    UserForce force;
};

class UserForceDual : public ScalarForce_<Dual> {
public:
    explicit UserForceDual(const UserForce& force) : force(force) {}
    void calcForce(const State_<Dual>& state,
                   std::vector<SpatialVec_<Dual>>& bodyForces,
                   std::vector<Dual>& mobilityForces) const override
    {   force.calcForce(state, bodyForces, mobilityForces); }
    Dual calcPotentialEnergy(const State_<Dual>& state) const override
    {   return force.calcPotentialEnergy(state); }
    void calcZDot(const State_<Dual>& state,
                  std::span<Dual> zdot) const override
    {   zdot[*force.z] = force.calcZDot(state); }
private:
    UserForce force;
};

// Leaves a force element out.
class NoForce : public ScalarForce_<Dual> {
public:
    void calcForce(const State_<Dual>&, std::vector<SpatialVec_<Dual>>&,
                   std::vector<Dual>&) const override {}
};

// A Force::Custom with a ScalarForce_ implementation, against the same force
// for Real, and an unsupported force type opted out by an implementation that
// adds nothing (its Real force is zero here).
void testUserForces() {
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    GeneralForceSubsystem forces(system);
    const Body::Rigid body(MassProperties(1.5, Vec3(0.1, -0.4, 0.2),
                                          UnitInertia(1.2, 1.1, 0.9)));
    MobilizedBody::Pin pin(matter.Ground(), Transform(Vec3(0, 0.5, 0)), body,
                           Transform(Vec3(0.2, 1, 0)));
    MobilizedBody::Ball ball(pin, Transform(Vec3(0.1, -0.5, 0)), body,
                             Transform(Vec3(0, 0.7, 0.1)));
    MobilizedBody::Free free(matter.Ground(), Transform(Vec3(1, 0, 0)), body,
                             Transform());
    const UserForce user{ball, free, pin, free, Vec3(0.1, 0.2, 0),
                         Vec3(0, -0.3, 0.1), 5, 0.7, 0.4, &forces};
    Force::Custom custom(forces, new UserForceReal(user));
    custom.setScalarImplementation<Dual>(std::make_shared<UserForceDual>(user));
    Force::MobilityLinearStop stop(forces, pin, MobilizerQIndex(0), 100, 1,
                                   -10, 10);
    stop.setScalarImplementation<Dual>(std::make_shared<NoForce>());
    Force::Gravity(forces, matter, -YAxis, 9.8);

    State state = system.realizeTopology();
    system.realize(state, Stage::Instance);
    const int nq = state.getNQ(), nu = state.getNU();

    auto real = [&](const Vector& q, const Vector& u) {
        State s = state;
        s.updQ() = q; s.updU() = u;
        system.realize(s, Stage::Acceleration);
        std::vector<Real> out;
        append(out, system.getRigidBodyForces(s, Stage::Dynamics));
        append(out, system.getMobilityForces(s, Stage::Dynamics));
        append(out, system.calcPotentialEnergy(s));
        append(out, s.getZDot());
        return out;
    };
    State_<Dual> sx = system.createState<Dual>(state);
    auto dual = [&](const std::vector<Dual>& q, const std::vector<Dual>& u) {
        sx.setQ(q); sx.setU(u);
        system.realize(sx, Stage::Dynamics);
        std::vector<Dual> out, zdot;
        append(out, system.getRigidBodyForces(sx));
        append(out, system.getMobilityForces(sx));
        append(out, system.calcPotentialEnergy(sx));
        system.calcForceZDot(sx, zdot);
        append(out, zdot);
        return out;
    };

    for (int trial=0; trial < 3; ++trial) {
        const Vector q = randVector(nq), u = randVector(nu);
        const Vector dq = randVector(nq), du = randVector(nu);
        // The user force's z, too.
        const Vector z = randVector(1), dz = randVector(1);
        sx.setZ(toDual(z, dz));
        const std::vector<Dual> y = dual(toDual(q, dq), toDual(u, du));
        const Real h = 1e-6;
        state.updZ() = z;
        const std::vector<Real> y0 = real(q, u);
        state.updZ() = z + h*dz;
        const std::vector<Real> yp = real(q + h*dq, u + h*du);
        state.updZ() = z - h*dz;
        const std::vector<Real> ym = real(q - h*dq, u - h*du);
        SimTK_TEST(y.size() == y0.size());
        for (size_t i=0; i < y0.size(); ++i) {
            SimTK_TEST_EQ_TOL(y[i].value(), y0[i], 1e-12);
            SimTK_TEST_EQ_TOL(y[i].deriv(), (yp[i] - ym[i])/(2*h), 1e-6);
        }
    }

    // zdot needs Stage::Dynamics, and is resized if needed.
    std::vector<Dual> zdot(3, Dual(7));
    system.calcForceZDot(sx, zdot);
    SimTK_TEST(zdot.size() == 1);
    sx.setU(toDual(randVector(nu), randVector(nu)));
    SimTK_TEST_MUST_THROW(system.calcForceZDot(sx, zdot));
    system.realize(sx, Stage::Dynamics);

    checkForceContributions(system, forces, state, sx);

    // The helpers check their arguments.
    SimTK_TEST_MUST_THROW(pin.getOneQ(sx, 1));
    SimTK_TEST_MUST_THROW(pin.getOneU(sx, -1));
    std::vector<Dual> f(nu - 1);
    SimTK_TEST_MUST_THROW(free.applyOneMobilityForce(sx, 5, Dual(1), f));
    std::vector<SpatialVec_<Dual>> F(1);
    SimTK_TEST_MUST_THROW(free.applyBodyTorque(sx, Vec<3,Dual>(Dual(1)), F));
}

// A registered implementation replaces a supported type's equations, and a
// State_ uses the implementations registered when it is first realized.
void testScalarImplementations() {
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    GeneralForceSubsystem forces(system);
    MobilizedBody::Pin pin(matter.Ground(), Transform(),
                           Body::Rigid(MassProperties(1, Vec3(0), Inertia(1))),
                           Transform(Vec3(0, 1, 0)));
    Force::MobilityConstantForce force(forces, pin, MobilizerUIndex(0), 2);
    Force::Custom custom(forces, new UserForceReal(
        UserForce{pin, matter.Ground(), pin, pin, Vec3(0), Vec3(1, 0, 0), 1,
                  0, 0, &forces}));
    SimTK_TEST(!force.getScalarImplementation<Dual>());

    State state = system.realizeTopology();
    system.realize(state, Stage::Instance);
    auto mobilityForce = [&](const State_<Dual>& sx) {
        system.realize(sx, Stage::Dynamics);
        return system.getMobilityForces(sx)[0].value();
    };
    // The Custom force is unsupported, without an implementation.
    State_<Dual> unsupported = system.createState<Dual>(state);
    SimTK_TEST_MUST_THROW(system.realize(unsupported, Stage::Dynamics));
    State_<Dual> first = system.createState<Dual>(state);

    const auto none = std::make_shared<NoForce>();
    custom.setScalarImplementation<Dual>(none);
    SimTK_TEST(custom.getScalarImplementation<Dual>() == none);
    SimTK_TEST(!custom.getScalarImplementation<double>());
    // first hadn't been realized yet, so it uses the implementation;
    // unsupported had been (through Stage::Instance), so it doesn't.
    SimTK_TEST_EQ(mobilityForce(first), 2);
    SimTK_TEST_MUST_THROW(system.realize(unsupported, Stage::Dynamics));

    // Replacing the built-in equations, for State_ objects realized afterwards.
    force.setScalarImplementation<Dual>(none);
    SimTK_TEST_EQ(mobilityForce(system.createState<Dual>(state)), 0);
    SimTK_TEST_EQ(mobilityForce(first), 2);
    force.setScalarImplementation<Dual>(nullptr);
    SimTK_TEST(!force.getScalarImplementation<Dual>());
    SimTK_TEST_EQ(mobilityForce(system.createState<Dual>(state)), 2);
}

// The mass matrix operators can be used in place (output = input).
void testInPlace() {
    TestSystem sys(Tree);
    const int nu = sys.state.getNU();
    State s = sys.state;
    s.updQ() = randVector(s.getNQ());
    sys.system.realize(s, Stage::Position);
    const Vector v = randVector(nu), dv = randVector(nu);
    Vector Mv, MInvV, inPlace = v;
    sys.matter.multiplyByM(s, v, Mv);
    sys.matter.multiplyByM(s, inPlace, inPlace);
    SimTK_TEST_EQ(inPlace, Mv);
    inPlace = v;
    sys.matter.multiplyByMInv(s, v, MInvV);
    sys.matter.multiplyByMInv(s, inPlace, inPlace);
    SimTK_TEST_EQ(inPlace, MInvV);

    State_<Dual> sx = sys.system.createState<Dual>(s);
    sys.system.realize(sx, Stage::Position);
    const std::vector<Dual> vx = toDual(v, dv);
    std::vector<Dual> Mvx, MInvVx, inPlaceX = vx;
    sys.matter.multiplyByM(sx, vx, Mvx);
    sys.matter.multiplyByM(sx, inPlaceX, inPlaceX);
    for (int i=0; i < nu; ++i) {
        SimTK_TEST_EQ(inPlaceX[i].value(), Mvx[i].value());
        SimTK_TEST_EQ(inPlaceX[i].deriv(), Mvx[i].deriv());
        SimTK_TEST_EQ(Mvx[i].value(), Mv[i]);
    }
    // The dynamics operators, with an input that's also the output.
    sys.system.realize(sx, Stage::Velocity);
    const std::vector<Dual> fx = toDual(randVector(nu), randVector(nu));
    std::vector<Dual> udotX, aliased = fx;
    std::vector<SpatialVec_<Dual>> A_GB;
    sys.matter.calcAccelerationIgnoringConstraints(sx, fx, {}, udotX, A_GB);
    sys.matter.calcAccelerationIgnoringConstraints(sx, aliased, {}, aliased,
                                                   A_GB);
    for (int i=0; i < nu; ++i) {
        SimTK_TEST_EQ(aliased[i].value(), udotX[i].value());
        SimTK_TEST_EQ(aliased[i].deriv(), udotX[i].deriv());
    }
    std::vector<Dual> residualX;
    sys.matter.calcResidualForceIgnoringConstraints(sx, fx, {}, udotX,
                                                    residualX);
    aliased = udotX; // knownUdot is the output
    sys.matter.calcResidualForceIgnoringConstraints(sx, fx, {}, aliased,
                                                    aliased);
    for (int i=0; i < nu; ++i) {
        SimTK_TEST_EQ(aliased[i].value(), residualX[i].value());
        SimTK_TEST_EQ(aliased[i].deriv(), residualX[i].deriv());
    }
    aliased = fx; // the mobility forces are the output
    sys.matter.calcResidualForceIgnoringConstraints(sx, aliased, {}, udotX,
                                                    aliased);
    for (int i=0; i < nu; ++i) {
        SimTK_TEST_EQ(aliased[i].value(), residualX[i].value());
        SimTK_TEST_EQ(aliased[i].deriv(), residualX[i].deriv());
    }
    sys.system.realize(sx, Stage::Position);

    inPlaceX = vx;
    sys.matter.multiplyByMInv(sx, vx, MInvVx);
    sys.matter.multiplyByMInv(sx, inPlaceX, inPlaceX);
    for (int i=0; i < nu; ++i) {
        SimTK_TEST_EQ(inPlaceX[i].value(), MInvVx[i].value());
        SimTK_TEST_EQ(inPlaceX[i].deriv(), MInvVx[i].deriv());
        SimTK_TEST_EQ(MInvVx[i].value(), MInvV[i]);
    }
}

// The constraint operators can be used in place: a slider whose q is
// coupled to zero, and a second, free slider, so there are fewer constraint
// equations than mobilities.
void testConstraintOperatorsInPlace() {
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    const Body::Rigid body(MassProperties(1, Vec3(0), Inertia(1)));
    MobilizedBody::Slider slider(matter.Ground(), body);
    MobilizedBody::Slider free(slider, body);
    const std::vector<MobilizedBodyIndex> coupled{
        slider.getMobilizedBodyIndex()};
    const std::vector<MobilizerQIndex> qIndex{MobilizerQIndex(0)};
    Constraint::CoordinateCoupler(matter,
        new Function::Linear(Vector(Vec2(1, 0))), coupled, qIndex);
    State state = system.realizeTopology();
    system.realize(state, Stage::Instance);
    State_<Dual> sx = system.createState<Dual>(state);
    system.realize(sx, Stage::Velocity);

    // The acceleration errors for known udots (3 for the coupled slider).
    const std::vector<Dual> udot{Dual(3, 1), Dual(-2, 0.5)};
    std::vector<Dual> pvaerr, aliased = udot;
    matter.calcConstraintAccelerationErrors(sx, udot, pvaerr);
    SimTK_TEST(pvaerr.size() == 1);
    SimTK_TEST_EQ(pvaerr[0].value(), 3.);
    matter.calcConstraintAccelerationErrors(sx, aliased, aliased);
    SimTK_TEST(aliased.size() == 1);
    SimTK_TEST_EQ(aliased[0].value(), pvaerr[0].value());
    SimTK_TEST_EQ(aliased[0].deriv(), pvaerr[0].deriv());

    // The forces for a multiplier of 3.
    const std::vector<Dual> lambda{Dual(3, 1)};
    std::vector<SpatialVec_<Dual>> F;
    std::vector<Dual> f, GtLambda;
    matter.calcConstraintForcesFromMultipliers(sx, lambda, F, f);
    SimTK_TEST(f.size() == 2);
    SimTK_TEST_EQ(f[0].value(), 3.);
    aliased = lambda;
    matter.calcConstraintForcesFromMultipliers(sx, aliased, F, aliased);
    SimTK_TEST(aliased.size() == 2);
    for (int i=0; i < 2; ++i) {
        SimTK_TEST_EQ(aliased[i].value(), f[i].value());
        SimTK_TEST_EQ(aliased[i].deriv(), f[i].deriv());
    }
    matter.multiplyByGTranspose(sx, lambda, GtLambda);
    aliased = lambda;
    matter.multiplyByGTranspose(sx, aliased, aliased);
    SimTK_TEST(aliased.size() == 2);
    for (int i=0; i < 2; ++i) {
        SimTK_TEST_EQ(aliased[i].value(), GtLambda[i].value());
        SimTK_TEST_EQ(aliased[i].deriv(), GtLambda[i].deriv());
    }
}

// A user-written Custom mobilizer (a pin about z), whose Real-only methods
// can't be evaluated with other scalar types.
class CustomPin : public MobilizedBody::Custom::Implementation {
public:
    explicit CustomPin(SimbodyMatterSubsystem& matter)
    :   Implementation(matter, 1, 1, 1) {}
    Implementation* clone() const override {return new CustomPin(*this);}
    Transform calcMobilizerTransformFromQ(const State&, int,
                                          const Real* q) const override
    {   return Transform(Rotation(q[0], ZAxis), Vec3(0)); }
    SpatialVec multiplyByHMatrix(const State&, int,
                                 const Real* u) const override
    {   return SpatialVec(Vec3(0, 0, u[0]), Vec3(0)); }
    void multiplyByHTranspose(const State&, const SpatialVec& F, int,
                              Real* f) const override {f[0] = F[0][2];}
    SpatialVec multiplyByHDotMatrix(const State&, int,
                                    const Real*) const override
    {   return SpatialVec(Vec3(0), Vec3(0)); }
    void multiplyByHDotTranspose(const State&, const SpatialVec&, int,
                                 Real* f) const override {f[0] = 0;}
};

void testUnsupported() {
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    MobilizedBody::Custom(matter.Ground(), new CustomPin(matter),
                          Body::Rigid(MassProperties(1, Vec3(0), Inertia(1))));
    const State state = system.realizeTopology();
    system.realize(state, Stage::Instance);
    State_<Dual> sx = system.createState<Dual>(state);
    SimTK_TEST_MUST_THROW(system.realize(sx, Stage::Instance));
}

// A Rod whose endpoints coincide (or nearly) has no direction. Real uses F's
// z axis. Other scalar types (which can't branch) regularize the distance, so
// the position error, its derivatives, and the forces are consistent and
// finite for any displacement, including tiny ones along F's axes.
void testRodNearlyCoincidentEndpoints() {
    RodConstraintKernel rod;
    rod.p_FSf = Vec3(0.1, 0.2, 0.3); rod.p_BSb = Vec3(-0.2, 0.1, 0.4);
    rod.length = 1;
    const Transform X_AF(Rotation(0.7, UnitVec3(1, 2, 3)), Vec3(0.5, -0.2, 1));
    const Rotation R_AB(-0.4, UnitVec3(0, 1, 1));
    const Vec3 Fx = X_AF.x().asVec3(), Fz = X_AF.z().asVec3();
    const Vec3 p_ASf = X_AF*rod.p_FSf;
    // B translates along F's z axis with unit speed; F is fixed.
    const SpatialVec V_AF(Vec3(0), Vec3(0)), V_AB(Vec3(0), Fz);
    for (const Vec3& d : {Vec3(0), Vec3(-TinyReal*Fz), Vec3(TinyReal*Fx),
                          Vec3(1e-3*Vec3(1, 2, 3))}) {
        // Sb is at Sf + d. With q' giving V_AB, perr' must be verr, and
        // verr' must be aerr (the accelerations are zero).
        const Vec3 p_AB = p_ASf + d - R_AB*rod.p_BSb;
        Transform_<Dual> X_AFx = sbCast<Dual>(X_AF);
        Transform_<Dual> X_ABx(sbCast<Dual>(R_AB),
            Vec<3,Dual>(Dual(p_AB[0], Fz[0]), Dual(p_AB[1], Fz[1]),
                        Dual(p_AB[2], Fz[2])));
        const SpatialVec_<Dual> V_AFx(sbCast<Dual>(V_AF[0]),
                                      sbCast<Dual>(V_AF[1]));
        const SpatialVec_<Dual> V_ABx(sbCast<Dual>(V_AB[0]),
                                      sbCast<Dual>(V_AB[1]));
        const SpatialVec_<Dual> zero(Vec<3,Dual>(Dual(0)), Vec<3,Dual>(Dual(0)));
        RodConstraintKernel::PositionCache<Dual> pc;
        RodConstraintKernel::VelocityCache<Dual> vc;
        rod.calcPositionCache(X_AFx, X_ABx, pc);
        rod.calcVelocityCache(pc, V_AFx, V_ABx, vc);
        Dual perr, verr, aerr;
        rod.calcPositionErrors(X_AFx, X_ABx, &perr);
        rod.calcPositionDotErrors(pc, V_AFx, V_ABx, &verr);
        rod.calcPositionDotDotErrors(pc, vc, zero, zero, &aerr);
        SimTK_TEST(std::isfinite(perr.deriv()) && std::isfinite(verr.deriv()));
        SimTK_TEST_EQ(perr.deriv(), verr.value());
        SimTK_TEST_EQ_TOL(verr.deriv(), aerr.value(), 1e-10*(1 + std::abs(aerr.value())));
        // The forces are finite, and away from coincidence they match Real's.
        const Dual lambda(2.5);
        SpatialVec_<Dual> FF = zero, FB = zero;
        rod.addInPositionConstraintForces(pc, &lambda, FF, FB);
        RodConstraintKernel::PositionCache<Real> pcReal;
        rod.calcPositionCache(X_AF, Transform(R_AB, p_AB), pcReal);
        SpatialVec FFReal(Vec3(0), Vec3(0)), FBReal(Vec3(0), Vec3(0));
        const Real lambdaReal = lambda.value();
        rod.addInPositionConstraintForces(pcReal, &lambdaReal, FFReal, FBReal);
        for (int k=0; k < 2; ++k)
            for (int i=0; i < 3; ++i) {
                SimTK_TEST(std::isfinite(FB[k][i].value())
                           && std::isfinite(FB[k][i].deriv()));
                if (d.norm() > 1e-6)
                    SimTK_TEST_EQ(FB[k][i].value(), FBReal[k][i]);
            }
    }
}

// Disabled constraints (such as OpenSim's coordinate locks) are allowed, and
// so are enabled ones of the supported types, but not enabled ones of other
// types.
void testConstraints() {
    compareConstraintsDualToSimbody();

    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    MobilizedBody::Pin body(matter.Ground(), Transform(),
        Body::Rigid(MassProperties(1, Vec3(0, -1, 0), Inertia(1))),
        Transform());
    Constraint::ConstantSpeed lock(body, 0.);
    lock.setDisabledByDefault(true);
    State state = system.realizeTopology();
    system.realize(state, Stage::Instance);
    State_<Dual> sx = system.createState<Dual>(state);
    system.realize(sx, Stage::Velocity);
    SimTK_TEST(sx.getSystemStage() == Stage::Velocity);

    lock.enable(state);
    system.realize(state, Stage::Instance);
    State_<Dual> enabled = system.createState<Dual>(state);
    SimTK_TEST_MUST_THROW(system.realize(enabled, Stage::Instance));
}

int main() {
    SimTK_START_TEST("TestMultibodyScalarDual");
        SimTK_SUBTEST(testChain);
        SimTK_SUBTEST(testTree);
        SimTK_SUBTEST(testMobilizers);
        SimTK_SUBTEST(testStages);
        SimTK_SUBTEST(testForceSubsystems);
        SimTK_SUBTEST(testForceElements);
        SimTK_SUBTEST(testUserForces);
        SimTK_SUBTEST(testScalarImplementations);
        SimTK_SUBTEST(testInPlace);
        SimTK_SUBTEST(testConstraintOperatorsInPlace);
        SimTK_SUBTEST(testUnsupported);
        SimTK_SUBTEST(testConstraints);
        SimTK_SUBTEST(testRodNearlyCoincidentEndpoints);
    SimTK_END_TEST();
}
