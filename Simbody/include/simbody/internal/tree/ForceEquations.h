#ifndef SimTK_SIMBODY_FORCE_EQUATIONS_H_
#define SimTK_SIMBODY_FORCE_EQUATIONS_H_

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

/** @file
The equations of the built-in force elements that support scalar types other
than Real, and descriptions of a GeneralForceSubsystem's enabled forces for
evaluating them with those types (as ConstraintEquations.h does for
constraints).

The kernels (first) hold a force element's (Real) parameters and compute its
forces and potential energy, as templates on the scalar type T, from the
kinematics of the bodies or mobilizers it acts on, which are passed
explicitly rather than taken from a State. The Real force implementations
call these with T=Real, and MatterScalarRep<T> (in MultibodyScalarImpl.h)
calls them with other scalar types, so the equations are written once.

The descriptions (last) are used when a State_<T> is realized through
Stage::Instance: GeneralForceSubsystem::calcForceDescriptions() asks each
enabled force for its equations, with its parameters from the Real State.
The equations are plain data (a kernel with the bodies or mobilities it acts
on), so they can be created by the compiled library and then evaluated with
any scalar type: each equation type has the same member template, which is
called through std::visit.

These are Simbody implementation details. **/

#include "simbody/internal/common.h"
#include "simbody/internal/tree/SimbodyTreeState.h"
#include "SimTKcommon/internal/RealScalarType.h" // minOf()

#include <optional>
#include <variant>
#include <vector>

namespace SimTK {

//==============================================================================
//                                  KERNELS
//==============================================================================

// Force::Gravity on one body: the gravity force on its mass center, with
// gravity = g*d and zeroPEOffset = g*z (z the zero height).
struct GravityForceKernel {
    Vec3 gravity;
    Real zeroPEOffset;

    // Set F_GB to the body's gravity force (in G, about the body origin), and
    // return m*(~gravity*p_G_CB + zeroPEOffset), which is subtracted from the
    // potential energy (height is in the -gravity direction).
    template <class T>
    T calcBodyForce(Real m, const Vec3& p_CB, const Transform_<T>& X_GB,
                    SpatialVec_<T>& F_GB) const {
        const Vec<3,T> p_CB_G = X_GB.R()*sbCast<T>(p_CB); // exp. in G
        const Vec<3,T> p_G_CB = X_GB.p() + p_CB_G;        // meas. in G
        const Vec<3,T> F_CB_G = sbCast<T>(Vec3(m*gravity)); // at mass center
        F_GB = SpatialVec_<T>(p_CB_G % F_CB_G, F_CB_G);
        return m*(~sbCast<T>(gravity)*p_G_CB + T(zeroPEOffset));
    }
};

// Force::UniformGravity on one body.
struct UniformGravityForceKernel {
    Vec3 g;
    Real zeroHeight;

    template <class T>
    void addInBodyForce(Real m, const Vec3& com_B, const Transform_<T>& X_GB,
                        SpatialVec_<T>& F_GB) const {
        const Vec<3,T> com_B_G = X_GB.R()*sbCast<T>(com_B);
        const Vec<3,T> frc_G   = sbCast<T>(Vec3(m*g));
        F_GB += SpatialVec_<T>(com_B_G % frc_G, frc_G);
    }
    // m*(~g*com_G + zeroHeight), which is subtracted from the potential
    // energy.
    template <class T>
    T calcBodyPotentialEnergyTerm(Real m, const Vec3& com_B,
                                  const Transform_<T>& X_GB) const {
        const Vec<3,T> com_B_G = X_GB.R()*sbCast<T>(com_B);
        const Vec<3,T> com_G   = X_GB.p() + com_B_G;
        return m*(~sbCast<T>(g)*com_G + T(zeroHeight));
    }
};

// Force::TwoPointLinearSpring between station1 on body 1 and station2 on
// body 2: tension k(d - x0) for distance d.
struct TwoPointLinearSpringForceKernel {
    Vec3 station1, station2;
    Real k, x0;

    template <class T>
    void addInForces(const Transform_<T>& X_GB1, const Transform_<T>& X_GB2,
                     SpatialVec_<T>& F_GB1, SpatialVec_<T>& F_GB2) const {
        const Vec<3,T> s1_G = X_GB1.R() * sbCast<T>(station1);
        const Vec<3,T> s2_G = X_GB2.R() * sbCast<T>(station2);
        const Vec<3,T> p1_G = X_GB1.p() + s1_G; // measured from ground origin
        const Vec<3,T> p2_G = X_GB2.p() + s2_G;
        const Vec<3,T> r_G       = p2_G - p1_G; // from point1 to point2
        const T        d         = r_G.norm();  // distance between the points
        const T        stretch   = d - x0;      // + -> tension
        const T        frcScalar = k*stretch;   // k(x-x0)
        const Vec<3,T> f1_G = (frcScalar/d) * r_G;
        F_GB1 += SpatialVec_<T>(s1_G % f1_G, f1_G);
        F_GB2 -= SpatialVec_<T>(s2_G % f1_G, f1_G);
    }
    template <class T>
    T calcPotentialEnergy(const Transform_<T>& X_GB1,
                          const Transform_<T>& X_GB2) const {
        const Vec<3,T> s1_G = X_GB1.R() * sbCast<T>(station1);
        const Vec<3,T> s2_G = X_GB2.R() * sbCast<T>(station2);
        const Vec<3,T> p1_G = X_GB1.p() + s1_G;
        const Vec<3,T> p2_G = X_GB2.p() + s2_G;
        const Vec<3,T> r_G     = p2_G - p1_G;
        const T        d       = r_G.norm();
        const T        stretch = d - x0;
        return k*stretch*stretch/2; // 1/2 k (x-x0)^2
    }
};

// Force::TwoPointLinearDamper: force damping*(relative velocity along the
// line between the stations).
struct TwoPointLinearDamperForceKernel {
    Vec3 station1, station2;
    Real damping;

    template <class T>
    void addInForces(const Transform_<T>& X_GB1, const Transform_<T>& X_GB2,
                     const SpatialVec_<T>& V_GB1, const SpatialVec_<T>& V_GB2,
                     SpatialVec_<T>& F_GB1, SpatialVec_<T>& F_GB2) const {
        const Vec<3,T> s1_G = X_GB1.R() * sbCast<T>(station1);
        const Vec<3,T> s2_G = X_GB2.R() * sbCast<T>(station2);
        const Vec<3,T> p1_G = X_GB1.p() + s1_G;
        const Vec<3,T> p2_G = X_GB2.p() + s2_G;
        const Vec<3,T> v1_G = V_GB1[1] + V_GB1[0] % s1_G; // station velocities
        const Vec<3,T> v2_G = V_GB2[1] + V_GB2[0] % s2_G;
        const Vec<3,T> vRel = v2_G - v1_G;
        const Vec<3,T> r_G  = p2_G - p1_G;
        const Vec<3,T> d    = r_G/r_G.norm(); // direction from point1 to 2
        const T        frc  = damping*dot(vRel, d); // c*v
        const Vec<3,T> f1_G = frc*d;
        F_GB1 += SpatialVec_<T>(s1_G % f1_G, f1_G);
        F_GB2 -= SpatialVec_<T>(s2_G % f1_G, f1_G);
    }
};

// Force::TwoPointConstantForce: a constant force along the line between the
// stations (+ pushes them apart).
struct TwoPointConstantForceKernel {
    Vec3 station1, station2;
    Real force;

    template <class T>
    void addInForces(const Transform_<T>& X_GB1, const Transform_<T>& X_GB2,
                     SpatialVec_<T>& F_GB1, SpatialVec_<T>& F_GB2) const {
        const Vec<3,T> s1_G = X_GB1.R() * sbCast<T>(station1);
        const Vec<3,T> s2_G = X_GB2.R() * sbCast<T>(station2);
        const Vec<3,T> p1_G = X_GB1.p() + s1_G;
        const Vec<3,T> p2_G = X_GB2.p() + s2_G;
        const Vec<3,T> r_G  = p2_G - p1_G;
        const T        x    = r_G.norm();
        const Vec<3,T> d    = r_G/x;
        const Vec<3,T> f2_G = force * d;
        F_GB1 -= SpatialVec_<T>(s1_G % f2_G, f2_G);
        F_GB2 += SpatialVec_<T>(s2_G % f2_G, f2_G);
    }
};

// Force::MobilityLinearSpring on one generalized coordinate.
struct MobilityLinearSpringForceKernel {
    Real k, q0;

    template <class T> T calcForce(const T& q) const {return -k*(q-q0);}
    template <class T> T calcPotentialEnergy(const T& q) const {
        const T x = q - q0;
        return k*(x*x)/2;
    }
};

// Force::MobilityLinearDamper on one generalized speed.
struct MobilityLinearDamperForceKernel {
    Real damping;

    template <class T> T calcForce(const T& u) const {return -damping*u;}
};

// Force::ConstantForce at a station of a body.
struct ConstantForceKernel {
    Vec3 station, force;

    template <class T>
    void addInForce(const Transform_<T>& X_GB, SpatialVec_<T>& F_GB) const {
        const Vec<3,T> station_G = X_GB.R() * sbCast<T>(station);
        const Vec<3,T> force_G   = sbCast<T>(force);
        F_GB += SpatialVec_<T>(station_G % force_G, force_G);
    }
};

// Force::LinearBushing between frame F on body 1 and frame M on body 2, with
// generalized coordinates q: the body-fixed XYZ angles of M in F, then the
// position of M's origin in F; and stiffness k and damping c on q and qdot.
// The position, velocity, and force quantities are computed in stages, which
// the Real bushing caches in the State.
struct LinearBushingForceKernel {
    Transform X_B1F, X_B2M;
    Vec6      k, c;

    template <class T> struct PositionCache {
        Transform_<T> X_GF, X_GM, X_FM;
        Vec<3,T>      p_B1F_G, p_B2M_G, p_FM_G;
        Vec<6,T>      q;
    };
    template <class T> struct VelocityCache {
        SpatialVec_<T> V_GF, V_GM, V_FM;
        Vec<6,T>       qdot;
    };
    template <class T> struct ForceCache {
        SpatialVec_<T> F_GF, F_GM;      // at bushing frames
        SpatialVec_<T> F_GB1, F_GB2;    // at body frames
        Vec<6,T>       f;               // scalar generalized forces
        T              power;
    };

    // The body-fixed XYZ angles of R. For Real, these are
    // R.convertRotationToBodyFixedXYZ(). Other scalar types can't branch, so
    // they use its formulas away from the singularity at cos(q1) = 0 (there,
    // the angles are undefined).
    template <class T>
    static Vec<3,T> calcBodyFixedXYZ(const Rotation_<T>& R_FM) {
        if constexpr (std::is_same<T,Real>::value) {
            return R_FM.convertRotationToBodyFixedXYZ();
        } else {
            const Mat<3,3,T>& R = R_FM.asMat33();
            const T Rsum = sqrt((R(0,0)*R(0,0) + R(0,1)*R(0,1)
                                 + R(1,2)*R(1,2) + R(2,2)*R(2,2)) / 2);
            return Vec<3,T>(atan2(-R(1,2), R(2,2)), atan2(R(0,2), Rsum),
                            atan2(-R(0,1), R(0,0)));
        }
    }

    template <class T>
    void calcPositionCache(const Transform_<T>& X_GB1,
                           const Transform_<T>& X_GB2,
                           PositionCache<T>& pc) const {
        pc.X_GF =     X_GB1*   sbCast<T>(X_B1F);  // 63 flops
        pc.X_GM =     X_GB2*   sbCast<T>(X_B2M);  // 63 flops
        pc.X_FM = ~pc.X_GF *pc.X_GM;              // 63 flops
        // Re-express local vectors in the Ground frame.
        pc.p_B1F_G =    X_GB1.R() * sbCast<T>(X_B1F.p()); // 15 flops
        pc.p_B2M_G =    X_GB2.R() * sbCast<T>(X_B2M.p()); // 15 flops
        pc.p_FM_G  = pc.X_GF.R()  * pc.X_FM.p();          // 15 flops
        // The 1-2-3 body B2-fixed Euler angles are the rotational
        // coordinates, and the translation in X_FM the translational ones.
        pc.q.template updSubVec<3>(0) = calcBodyFixedXYZ(pc.X_FM.R());
        pc.q.template updSubVec<3>(3) = pc.X_FM.p();
    }

    template <class T>
    T calcPotentialEnergy(const PositionCache<T>& pc) const {
        T pe2(0);
        for (int i=0; i<6; ++i)
            pe2 += k[i]*pc.q[i]*pc.q[i];
        return pe2 / 2;
    }

    template <class T>
    void calcVelocityCache(const PositionCache<T>& pc,
                           const SpatialVec_<T>& V_GB1,
                           const SpatialVec_<T>& V_GB2,
                           VelocityCache<T>& vc) const {
        const Rotation_<T>& R_GF = pc.X_GF.R();
        const Rotation_<T>& R_FM = pc.X_FM.R();
        const Vec<3,T>      q    = pc.q.template getSubVec<3>(0);
        vc.V_GF = SpatialVec_<T>(V_GB1[0], V_GB1[1] + V_GB1[0] % pc.p_B1F_G);
        vc.V_GM = SpatialVec_<T>(V_GB2[0], V_GB2[1] + V_GB2[0] % pc.p_B2M_G);
        // This is the velocity of M in F, but with the time derivative
        // taken in the Ground frame.
        const SpatialVec_<T> V_FM_G = vc.V_GM - vc.V_GF;
        // To get derivative in F, we must remove the part due to the
        // angular velocity w_GF of F in G.
        vc.V_FM = ~R_GF * SpatialVec_<T>(V_FM_G[0],
                                         V_FM_G[1] - vc.V_GF[0] % pc.p_FM_G);
        // Need angular velocity in M frame for conversion to qdot.
        const Vec<3,T>   w_FM_M = ~R_FM*vc.V_FM[0];
        const Mat<3,3,T> N_FM   = Rotation_<T>::calcNForBodyXYZInBodyFrame(q);
        vc.qdot.template updSubVec<3>(0) = N_FM * w_FM_M;
        vc.qdot.template updSubVec<3>(3) = vc.V_FM[1];
    }

    // The forces and power; returns the potential energy (cheap to do here).
    template <class T>
    T calcForceCache(const PositionCache<T>& pc, const VelocityCache<T>& vc,
                     ForceCache<T>& fc) const {
        const Rotation_<T>& R_GF = pc.X_GF.R();
        const Rotation_<T>& R_GM = pc.X_GM.R();
        // Stiffness generalized forces and potential energy.
        const Vec<6,T>& q = pc.q;
        Vec<6,T> fk; T pe2(0);
        for (int i=0; i<6; ++i)
            pe2 += (fk[i]=k[i]*q[i])*q[i];
        const Vec<6,T>& qd = vc.qdot;
        Vec<6,T> fv; fc.power = T(0);
        for (int i=0; i<6; ++i)
            fc.power += (fv[i]=c[i]*qd[i])*qd[i];
        fc.f = -(fk+fv); // generalized forces on body 2
        const Vec<3,T> fB2_q = fc.f.template getSubVec<3>(0); // in q basis
        const Vec<3,T> fM_F  = fc.f.template getSubVec<3>(3); // at M, exp. in F
        // moment = ~N*qforce, with N for the moment in the outboard body
        // frame, here M (see Force_LinearBushing.cpp).
        const Mat<3,3,T> N_FM = Rotation_<T>::calcNForBodyXYZInBodyFrame(
                                    q.template getSubVec<3>(0));
        const Vec<3,T> mB2_M = ~N_FM * fB2_q; // moment on body 2, exp. in M
        const Vec<3,T> mB2_G =  R_GM * mB2_M; // moment on body 2, exp. in G
        // The force on body 2 at OM, and -f on body 1, applied at OF.
        const Vec<3,T> fM_G = R_GF*fM_F;
        fc.F_GM = SpatialVec_<T>(  mB2_G,                       fM_G);
        fc.F_GF = SpatialVec_<T>(-(mB2_G + pc.p_FM_G % fM_G) , -fM_G);
        // Shift forces to body origins.
        fc.F_GB2 = SpatialVec_<T>(fc.F_GM[0] + pc.p_B2M_G % fc.F_GM[1],
                                  fc.F_GM[1]);
        fc.F_GB1 = SpatialVec_<T>(fc.F_GF[0] + pc.p_B1F_G % fc.F_GF[1],
                                  fc.F_GF[1]);
        return pe2/2;
    }
};

// SmoothSphereHalfSpaceForce between a sphere on body 1 and a half space on
// body 2 (the half space is x <= 0 in its frame on body 2): smooth Hertz and
// Hunt-Crossley normal forces and a smooth friction force. See
// SmoothSphereHalfSpaceForce.h. Its friction needs minOf() (fmin() for a
// class-type scalar).
struct SmoothSphereHalfSpaceForceKernel {
    Real      radius;
    Vec3      sphereLocation;   // on body 1, in body 1
    Transform halfSpaceFrame;   // on body 2, in body 2
    Real      stiffness, dissipation, staticFriction, dynamicFriction,
              viscousFriction, transitionVelocity, cf, bd, bv;

    // Adds in the forces on the sphere's and half space's bodies, and returns
    // the (approximate) potential energy.
    template <class T>
    T addInForces(const Transform_<T>& X_GB1, const Transform_<T>& X_GB2,
                  const SpatialVec_<T>& V_GB1, const SpatialVec_<T>& V_GB2,
                  SpatialVec_<T>& F_GB1, SpatialVec_<T>& F_GB2) const {
        using std::sqrt; using std::pow; using std::tanh;
        const Vec<3,T> halfSpaceX = sbCast<T>(Vec3(halfSpaceFrame.x()));
        // The indentation.
        const Vec<3,T> sphereOriginInGround =
            X_GB1 * sbCast<T>(sphereLocation);
        const Vec<3,T> sphereLocationInBody2 = ~X_GB2 * sphereOriginInGround;
        const Vec<3,T> distanceSphereHalfSpaceInBody2 =
            sphereLocationInBody2 - sbCast<T>(halfSpaceFrame.p());
        const T indentation = -(dot(distanceSphereHalfSpaceInBody2,
                                    -halfSpaceX) - radius);
        // The contact point location (in ground). The normal is pointing in
        // the direction of contact.
        const Vec<3,T> normal = X_GB2.R() * halfSpaceX;
        const Vec<3,T> contactPointPositionInGround = sphereOriginInGround
            + radius*normal;
        // Assuming the same relative stiffness for the two materials, the
        // point of contact is midway between the two surfaces (Sherman et al.
        // 2011).
        const Vec<3,T> contactPointPositionAdjustedInGround =
            contactPointPositionInGround - Real(1./2.)*indentation*normal;
        // The contact point velocity.
        const Vec<3,T> station1 = ~X_GB1 * contactPointPositionAdjustedInGround;
        const Vec<3,T> station2 = ~X_GB2 * contactPointPositionAdjustedInGround;
        const Vec<3,T> v1 = V_GB1[1] + V_GB1[0] % (X_GB1.R()*station1);
        const Vec<3,T> v2 = V_GB2[1] + V_GB2[0] % (X_GB2.R()*station2);
        const Vec<3,T> v = v1-v2;
        // The normal and tangential velocities.
        const T        vnormal  = dot(v, normal);
        const Vec<3,T> vtangent = v - vnormal*normal;
        // The Hertz force.
        const Real k = (1./2.)*std::pow(stiffness,2./3.);
        const T fh_pos = (4./3.)*k*std::sqrt(radius*k)*
            pow(sqrt(indentation*indentation+cf),3./2.);
        const T fh_smooth = fh_pos*(1./2.+(1./2.)*tanh(bd*indentation));
        // The potential energy is the integral of the Hertz force; this is
        // the original expression (2/5 fHertz indentation) with the smooth
        // approximation of fHertz.
        const T pe = Real(2./5.)*fh_smooth*indentation;
        // The Hunt-Crossley force.
        const Real c = dissipation;
        const T fhc_pos = fh_smooth*(1.+(3./2.)*c*vnormal);
        const T fhc_smooth = fhc_pos*(1./2.+(1./2.)*tanh(
            bv*(vnormal+(2./(3.*c)))));
        Vec<3,T> force = fhc_smooth*normal;
        // The friction force.
        const T aux = vtangent.normSqr()+cf;
        const T vslip = pow(aux,1./2.);
        const T vrel = vslip / transitionVelocity;
        const T ff = fhc_smooth*(minOf(vrel,T(1))*
            (dynamicFriction+2*(staticFriction-dynamicFriction)/(1+vrel*vrel))
            +viscousFriction*vslip);
        force += ff*(vtangent) / vslip;
        // Apply the force to the bodies.
        F_GB1 += SpatialVec_<T>((X_GB1.R()*station1) % (-force), -force);
        F_GB2 += SpatialVec_<T>((X_GB2.R()*station2) % force, force);
        return pe;
    }
};

//==============================================================================
//                            FORCE DESCRIPTIONS
//==============================================================================

/** The kinematics that force equations use: the bodies' poses X_GB and
velocities V_GB (indexed by MobilizedBodyIndex), and the matter subsystem's
q's and u's (indexed by QIndex and UIndex). The velocities are available
only at Stage::Velocity and later. **/
template <class T>
struct ForceKinematics_ {
    const SBTreePositionCache_<T>* tpc = nullptr;
    const SBTreeVelocityCache_<T>* tvc = nullptr;
    const T* q = nullptr;
    const T* u = nullptr;
    int nu = 0;

    const Transform_<T>& getX_GB(MobilizedBodyIndex b) const
    {   return tpc->getX_GB(b); }
    const SpatialVec_<T>& getV_GB(MobilizedBodyIndex b) const
    {   return tvc->getV_GB(b); }
};

/* Each equation type below has the member template
    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>* bodyForces,
                     T* mobilityForces, T& potentialEnergy) const;
which adds in its forces on the bodies (in G, indexed by MobilizedBodyIndex)
and mobilities (indexed by UIndex), and its potential energy. */

/** Force::Gravity on the bodies it applies to, with their (Real) mass
properties. **/
struct GravityForceEquations {
    GravityForceKernel              kernel;
    std::vector<MobilizedBodyIndex> bodies;      // not immune (none if g=0)
    std::vector<Real>               masses;
    std::vector<Vec3>               massCenters; // in the body frames

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>* F, T*,
                     T& pe) const {
        for (int i=0; i < (int)bodies.size(); ++i) {
            SpatialVec_<T> F_GB;
            pe -= kernel.calcBodyForce(masses[i], massCenters[i],
                                       k.getX_GB(bodies[i]), F_GB);
            F[bodies[i]] += F_GB;
        }
    }
};

/** Force::UniformGravity on every body but Ground. **/
struct UniformGravityForceEquations {
    UniformGravityForceKernel       kernel;
    std::vector<MobilizedBodyIndex> bodies;
    std::vector<Real>               masses;
    std::vector<Vec3>               massCenters;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>* F, T*,
                     T& pe) const {
        for (int i=0; i < (int)bodies.size(); ++i) {
            const Transform_<T>& X_GB = k.getX_GB(bodies[i]);
            kernel.addInBodyForce(masses[i], massCenters[i], X_GB, F[bodies[i]]);
            pe -= kernel.calcBodyPotentialEnergyTerm(masses[i], massCenters[i],
                                                     X_GB);
        }
    }
};

/** A force between two bodies with a two-point kernel above. **/
template <class Kernel>
struct TwoPointForceEquations {
    MobilizedBodyIndex body1, body2;
    Kernel             kernel;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>* F, T*,
                     T& pe) const {
        if constexpr (std::is_same<Kernel,
                                   TwoPointLinearDamperForceKernel>::value) {
            kernel.addInForces(k.getX_GB(body1), k.getX_GB(body2),
                               k.getV_GB(body1), k.getV_GB(body2),
                               F[body1], F[body2]);
        } else {
            kernel.addInForces(k.getX_GB(body1), k.getX_GB(body2),
                               F[body1], F[body2]);
        }
        if constexpr (std::is_same<Kernel,
                                   TwoPointLinearSpringForceKernel>::value)
            pe += kernel.calcPotentialEnergy(k.getX_GB(body1),
                                             k.getX_GB(body2));
    }
};

/** Force::LinearBushing between two bodies, and the derivative of its
dissipated energy (its force subsystem's z, at dissipatedEnergy), which is
the power it dissipates. **/
struct LinearBushingForceEquations {
    MobilizedBodyIndex       body1, body2;
    LinearBushingForceKernel kernel;
    ZIndex                   dissipatedEnergy;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>* F, T*,
                     T& pe) const {
        LinearBushingForceKernel::PositionCache<T> pc;
        LinearBushingForceKernel::VelocityCache<T> vc;
        LinearBushingForceKernel::ForceCache<T>    fc;
        kernel.calcPositionCache(k.getX_GB(body1), k.getX_GB(body2), pc);
        kernel.calcVelocityCache(pc, k.getV_GB(body1), k.getV_GB(body2), vc);
        pe += kernel.calcForceCache(pc, vc, fc);
        F[body2] += fc.F_GB2;
        F[body1] += fc.F_GB1;
    }
    // zdot is over the force subsystem's z's.
    template <class T>
    void addInZDot(const ForceKinematics_<T>& k, T* zdot) const {
        LinearBushingForceKernel::PositionCache<T> pc;
        LinearBushingForceKernel::VelocityCache<T> vc;
        LinearBushingForceKernel::ForceCache<T>    fc;
        kernel.calcPositionCache(k.getX_GB(body1), k.getX_GB(body2), pc);
        kernel.calcVelocityCache(pc, k.getV_GB(body1), k.getV_GB(body2), vc);
        kernel.calcForceCache(pc, vc, fc);
        zdot[dissipatedEnergy] += fc.power;
    }
};

/** SmoothSphereHalfSpaceForce between a sphere on body 1 and a half space on
body 2. **/
struct SmoothSphereHalfSpaceForceEquations {
    MobilizedBodyIndex               sphereBody, halfSpaceBody;
    SmoothSphereHalfSpaceForceKernel kernel;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>* F, T*,
                     T& pe) const {
        pe += kernel.addInForces(k.getX_GB(sphereBody), k.getX_GB(halfSpaceBody),
                                 k.getV_GB(sphereBody), k.getV_GB(halfSpaceBody),
                                 F[sphereBody], F[halfSpaceBody]);
    }
};

/** Force::MobilityLinearSpring on generalized coordinate q, applied to
generalized speed u. **/
struct MobilityLinearSpringForceEquations {
    QIndex q;
    UIndex u;
    MobilityLinearSpringForceKernel kernel;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>*, T* f,
                     T& pe) const {
        f[u] += kernel.calcForce(k.q[q]);
        pe += kernel.calcPotentialEnergy(k.q[q]);
    }
};

/** Force::MobilityLinearDamper on generalized speed u. **/
struct MobilityLinearDamperForceEquations {
    UIndex u;
    MobilityLinearDamperForceKernel kernel;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>*, T* f,
                     T&) const
    {   f[u] += kernel.calcForce(k.u[u]); }
};

/** A constant generalized force on generalized speed u
(Force::MobilityConstantForce, and Force::MobilityDiscreteForce with its
value from the Real State). **/
struct MobilityConstantForceEquations {
    UIndex u;
    Real   force;

    template <class T>
    void addInForces(const ForceKinematics_<T>&, SpatialVec_<T>*, T* f,
                     T&) const
    {   f[u] += force; }
};

/** Force::ConstantForce on a body. **/
struct ConstantForceEquations {
    MobilizedBodyIndex  body;
    ConstantForceKernel kernel;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>* F, T*,
                     T&) const
    {   kernel.addInForce(k.getX_GB(body), F[body]); }
};

/** Force::ConstantTorque on a body. **/
struct ConstantTorqueEquations {
    MobilizedBodyIndex body;
    Vec3               torque;

    template <class T>
    void addInForces(const ForceKinematics_<T>&, SpatialVec_<T>* F, T*,
                     T&) const
    {   F[body][0] += sbCast<T>(torque); }
};

/** Force::GlobalDamper: -damping*u on every generalized speed. **/
struct GlobalDamperEquations {
    Real damping;

    template <class T>
    void addInForces(const ForceKinematics_<T>& k, SpatialVec_<T>*, T* f,
                     T&) const {
        for (int i=0; i < k.nu; ++i) f[i] -= damping*k.u[i];
    }
};

/** Force::DiscreteForces, with the forces from the Real State (empty if
none). **/
struct DiscreteForcesEquations {
    std::vector<Real>       mobilityForces; // indexed by UIndex
    std::vector<SpatialVec> bodyForces;     // indexed by MobilizedBodyIndex

    template <class T>
    void addInForces(const ForceKinematics_<T>&, SpatialVec_<T>* F, T* f,
                     T&) const {
        for (int i=0; i < (int)mobilityForces.size(); ++i)
            f[i] += mobilityForces[i];
        for (int b=0; b < (int)bodyForces.size(); ++b)
            F[b] += SpatialVec_<T>(sbCast<T>(bodyForces[b][0]),
                                   sbCast<T>(bodyForces[b][1]));
    }
};

/** The equations of an enabled force of a supported type. **/
using ForceEquations = std::variant<
    GravityForceEquations,
    UniformGravityForceEquations,
    TwoPointForceEquations<TwoPointLinearSpringForceKernel>,
    TwoPointForceEquations<TwoPointLinearDamperForceKernel>,
    TwoPointForceEquations<TwoPointConstantForceKernel>,
    LinearBushingForceEquations,
    SmoothSphereHalfSpaceForceEquations,
    MobilityLinearSpringForceEquations,
    MobilityLinearDamperForceEquations,
    MobilityConstantForceEquations,
    ConstantForceEquations,
    ConstantTorqueEquations,
    GlobalDamperEquations,
    DiscreteForcesEquations>;

/** One enabled force, from the Real State: its index and its equations, or
nothing if its type doesn't support other scalar types yet. **/
struct ForceDescription {
    ForceIndex                    index;
    std::optional<ForceEquations> equations;
};

} // namespace SimTK

#endif // SimTK_SIMBODY_FORCE_EQUATIONS_H_
