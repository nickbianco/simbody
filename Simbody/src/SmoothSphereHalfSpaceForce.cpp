/* -------------------------------------------------------------------------- *
 *                               Simbody(tm)                                  *
 * -------------------------------------------------------------------------- *
 * This is part of the SimTK biosimulation toolkit originating from           *
 * Simbios, the NIH National Center for Physics-Based Simulation of           *
 * Biological Structures at Stanford, funded under the NIH Roadmap for        *
 * Medical Research, grant U54 GM072970. See https://simtk.org/home/simbody.  *
 *                                                                            *
 * Portions copyright (c) 2008-19 Stanford University and the Authors.        *
 * Authors: Antoine Falisse, Gil Serrancoli                                   *
 * Contributors: Peter Eastman                                                *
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

#include "SimTKmath.h"

#include "simbody/internal/common.h"
#include "simbody/internal/MobilizedBody.h"

#include "SmoothSphereHalfSpaceForceImpl.h"

namespace SimTK {

SimTK_INSERT_DERIVED_HANDLE_DEFINITIONS(SmoothSphereHalfSpaceForce,
    SmoothSphereHalfSpaceForceImpl, Force);

SmoothSphereHalfSpaceForce::SmoothSphereHalfSpaceForce
    (GeneralForceSubsystem& forces) :
    Force(new SmoothSphereHalfSpaceForceImpl(forces)) {
    updImpl().setForceSubsystem(forces, forces.adoptForce(*this));
}

SmoothSphereHalfSpaceForceImpl::SmoothSphereHalfSpaceForceImpl
    (GeneralForceSubsystem& subsystem) :
    subsystem(subsystem){
}

void SmoothSphereHalfSpaceForceImpl::realizeTopology(State& state) const {
    energyCacheIndex=state.allocateCacheEntry(subsystem.getMySubsystemIndex(),
        Stage::Dynamics, new Value<Real>());
}

void SmoothSphereHalfSpaceForce::setParameters
    (Real stiffness, Real dissipation, Real staticFriction,
    Real dynamicFriction, Real viscousFriction, Real transitionVelocity, Real
    cf, Real bd, Real bv) {
    updImpl().setParameters(stiffness, dissipation, staticFriction,
        dynamicFriction, viscousFriction, transitionVelocity, cf, bd, bv);
}

void SmoothSphereHalfSpaceForceImpl::setParameters
    (Real stiffness, Real dissipation,  Real staticFriction,
    Real dynamicFriction, Real viscousFriction, Real transitionVelocity, Real
    cf, Real bd, Real bv) {
    updParameters() = Parameters(stiffness, dissipation, staticFriction,
        dynamicFriction, viscousFriction, transitionVelocity, cf, bd, bv);
}

void SmoothSphereHalfSpaceForce::setStiffness(Real stiffness) {
    updImpl().parameters.stiffness = stiffness;
}

void SmoothSphereHalfSpaceForceImpl::setStiffness(Real stiffness) {
    parameters.stiffness = stiffness;
}

void SmoothSphereHalfSpaceForce::setDissipation(Real dissipation) {
    updImpl().parameters.dissipation = dissipation;
}

void SmoothSphereHalfSpaceForceImpl::setDissipation(Real dissipation) {
    parameters.dissipation = dissipation;
}

void SmoothSphereHalfSpaceForce::setStaticFriction(Real staticFriction) {
    updImpl().parameters.staticFriction = staticFriction;
}

void SmoothSphereHalfSpaceForceImpl::setStaticFriction(Real staticFriction) {
    parameters.staticFriction = staticFriction;
}

void SmoothSphereHalfSpaceForce::setDynamicFriction(Real dynamicFriction) {
    updImpl().parameters.dynamicFriction = dynamicFriction;
}

void SmoothSphereHalfSpaceForceImpl::setDynamicFriction(Real dynamicFriction) {
    parameters.dynamicFriction = dynamicFriction;
}

void SmoothSphereHalfSpaceForce::setViscousFriction(Real viscousFriction) {
    updImpl().parameters.viscousFriction = viscousFriction;
}

void SmoothSphereHalfSpaceForceImpl::setViscousFriction(Real viscousFriction) {
    parameters.viscousFriction = viscousFriction;
}

void SmoothSphereHalfSpaceForce::setTransitionVelocity(
    Real transitionVelocity) {
    updImpl().parameters.transitionVelocity = transitionVelocity;
}

void SmoothSphereHalfSpaceForceImpl::setTransitionVelocity
    (Real transitionVelocity) {
    parameters.transitionVelocity = transitionVelocity;
}

void SmoothSphereHalfSpaceForce::setConstantContactForce(Real cf) {
    updImpl().parameters.cf = cf;
}

void SmoothSphereHalfSpaceForceImpl::setConstantContactForce(Real cf) {
    parameters.cf = cf;
}

void SmoothSphereHalfSpaceForce::setHertzSmoothing(Real bd) {
    updImpl().parameters.bd = bd;
}

void SmoothSphereHalfSpaceForceImpl::setHertzSmoothing(Real bd) {
    parameters.bd = bd;
}

void SmoothSphereHalfSpaceForce::setHuntCrossleySmoothing(Real bv) {
    updImpl().parameters.bv = bv;
}

void SmoothSphereHalfSpaceForceImpl::setHuntCrossleySmoothing(Real bv) {
    parameters.bv = bv;
}

void SmoothSphereHalfSpaceForce::setContactSphereBody(
    MobilizedBody bodyInput1) {
    updImpl().bodySphere = bodyInput1;
}

void SmoothSphereHalfSpaceForceImpl::setContactSphereBody(
    MobilizedBody bodyInput1){
    bodySphere = bodyInput1;
}

void SmoothSphereHalfSpaceForce::setContactHalfSpaceBody(
    MobilizedBody bodyInput2) {
    updImpl().bodyHalfSpace = bodyInput2;
}

void SmoothSphereHalfSpaceForceImpl::setContactHalfSpaceBody(
    MobilizedBody bodyInput2){
    bodyHalfSpace = bodyInput2;
}

void SmoothSphereHalfSpaceForce::setContactSphereLocationInBody(
    Vec3 contactSphereLocation) {
    updImpl().contactSphereLocation = contactSphereLocation;
}

void SmoothSphereHalfSpaceForceImpl::setContactSphereLocationInBody(
    Vec3 contactSphereLocation) {
    contactSphereLocation = contactSphereLocation;
}

void SmoothSphereHalfSpaceForce::setContactHalfSpaceFrame(
    Transform halfSpaceFrame) {
    updImpl().contactHalfSpaceFrame = halfSpaceFrame;
}

void SmoothSphereHalfSpaceForceImpl::setContactHalfSpaceFrame(
    Transform halfSpaceFrame) {
    contactHalfSpaceFrame = halfSpaceFrame;
}

void SmoothSphereHalfSpaceForce::setContactSphereRadius(Real radius) {
    updImpl().contactSphereRadius = radius;
}

void SmoothSphereHalfSpaceForceImpl::setContactSphereRadius(Real radius) {
    contactSphereRadius = radius;
}

MobilizedBody SmoothSphereHalfSpaceForce::getBodySphere() {
    return updImpl().bodySphere;
}

MobilizedBody SmoothSphereHalfSpaceForceImpl::getBodySphere() {
    return bodySphere;
}

MobilizedBody SmoothSphereHalfSpaceForce::getBodyHalfSpace() {
    return updImpl().bodyHalfSpace;
}

MobilizedBody SmoothSphereHalfSpaceForceImpl::getBodyHalfSpace() {
    return bodyHalfSpace;
}

Vec3 SmoothSphereHalfSpaceForce::getContactSphereLocationInBody() {
    return updImpl().contactSphereLocation;
}

Vec3 SmoothSphereHalfSpaceForceImpl::getContactSphereLocationInBody() {
    return contactSphereLocation;
}

Real SmoothSphereHalfSpaceForce::getContactSphereRadius() {
    return updImpl().contactSphereRadius;
}

Real SmoothSphereHalfSpaceForceImpl::getContactSphereRadius() {
    return contactSphereRadius;
}

Transform SmoothSphereHalfSpaceForce::getContactHalfSpaceTransform() {
    return updImpl().contactHalfSpaceFrame;
}

Transform SmoothSphereHalfSpaceForceImpl::getContactHalfSpaceTransform() {
    return contactHalfSpaceFrame;
}

const SmoothSphereHalfSpaceForceImpl::Parameters&
    SmoothSphereHalfSpaceForceImpl::getParameters() const {
    return parameters;
}

SmoothSphereHalfSpaceForceImpl::Parameters& SmoothSphereHalfSpaceForceImpl::
    updParameters() {
    return parameters;
}

void SmoothSphereHalfSpaceForceImpl::getNormalContactHalfSpace(
    const State& state, UnitVec3& normalContactHalfSpace) const {
    normalContactHalfSpace =
        (bodyHalfSpace.getBodyRotation(state)*contactHalfSpaceFrame.x());
}

void SmoothSphereHalfSpaceForceImpl::getContactSphereOrigin(const State& state,
    Vec3& contactSphereOrigin) const {
    contactSphereOrigin =
        bodySphere.getBodyTransform(state) * contactSphereLocation;
}

// The equations are in SmoothSphereHalfSpaceForceKernel (ForceEquations.h),
// which is shared with other scalar types.
SmoothSphereHalfSpaceForceKernel SmoothSphereHalfSpaceForceImpl::getKernel()
    const {
    const Parameters& p = getParameters();
    return SmoothSphereHalfSpaceForceKernel{contactSphereRadius,
        contactSphereLocation, contactHalfSpaceFrame, p.stiffness,
        p.dissipation, p.staticFriction, p.dynamicFriction, p.viscousFriction,
        p.transitionVelocity, p.cf, p.bd, p.bv};
}

void SmoothSphereHalfSpaceForceImpl::calcForce(const State& state,
    Vector_<SpatialVec>& bodyForces, Vector_<Vec3>& particleForces,
    Vector& mobilityForces) const {
    Real& pe = Value<Real>::updDowncast(state.updCacheEntry(
        subsystem.getMySubsystemIndex(), energyCacheIndex)).upd();
    pe = getKernel().addInForces(bodySphere.getBodyTransform(state),
        bodyHalfSpace.getBodyTransform(state),
        bodySphere.getBodyVelocity(state), bodyHalfSpace.getBodyVelocity(state),
        bodyForces[bodySphere.getMobilizedBodyIndex()],
        bodyForces[bodyHalfSpace.getMobilizedBodyIndex()]);
}

std::optional<ForceEquations>
SmoothSphereHalfSpaceForceImpl::getForceEquations(const State&) const {
    return SmoothSphereHalfSpaceForceEquations{
        bodySphere.getMobilizedBodyIndex(),
        bodyHalfSpace.getMobilizedBodyIndex(), getKernel()};
}

Real SmoothSphereHalfSpaceForceImpl::calcPotentialEnergy(const State& state)
    const { return Value<Real>::downcast(state.getCacheEntry(
        subsystem.getMySubsystemIndex(), energyCacheIndex)).get();
}

} // namespace SimTK

