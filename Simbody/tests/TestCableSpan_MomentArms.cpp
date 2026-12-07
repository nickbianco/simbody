/*-----------------------------------------------------------------------------
                Simbody(tm) Test: Cable Moment Arms
-------------------------------------------------------------------------------
 Copyright (c) 2026 Authors.
 Authors: Nicholas Bianco

 Licensed under the Apache License, Version 2.0 (the "License"); you may
 not use this file except in compliance with the License. You may obtain a
 copy of the License at http://www.apache.org/licenses/LICENSE-2.0.

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 ----------------------------------------------------------------------------*/

#include "Simbody.h"

using namespace SimTK;

/**
This file contains tests for checking computed cable moment arms, which are
defined using the generalized force method, r_i = ~f * C_i / s (see
CableSpan::calcMomentArmsIgnoringConstraints()). The tests include mobilizers
whose generalized speeds are not the time derivatives of their generalized
coordinates (u != qdot), and coordinates coupled via holonomic and nonholonomic
constraints. Since the cable does no work on the bodies it wraps over, the
moment arms are checked against central finite differences of the cable length
along the coupled motion.
**/

// Compare the moment arms from CableSpan::calcMomentArmsIgnoringConstraints()
// with central finite differences of the cable length, and check that the
// moment arms are consistent with the lengthening speed, i.e.
// lengthDot = -~r * qdot.
void assertMomentArms(
    const std::string& testCase,
    MultibodySystem& system,
    CableSpan& cable,
    const std::function<void(State& s)>& setQ,
    const std::function<void(State& s)>& setU)
{
    cable.setCurveSegmentAccuracy(1e-12);
    cable.setSmoothnessTolerance(1e-10);

    // Initialize the system and state.
    system.realizeTopology();
    State s = system.getDefaultState();
    setQ(s);
    setU(s);
    system.realize(s, Stage::Velocity);

    for (CableSpanObstacleIndex ix(0); ix < cable.getNumObstacles(); ++ix) {
        SimTK_ASSERT2_ALWAYS(
            cable.isInContactWithObstacle(s, ix),
            "%s failed: Cable not in contact with obstacle %i",
            testCase.c_str(),
            ix);
    }

    Vector momentArms;
    cable.calcMomentArmsIgnoringConstraints(s, momentArms);
    SimTK_ASSERT1_ALWAYS(
        momentArms.size() == s.getNQ(),
        "%s failed: expected one moment arm per generalized coordinate",
        testCase.c_str());

    // Moment arms are consistent with the lengthening speed.
    const Real lengthDot = cable.calcLengthDot(s);
    const Real expectedLengthDot = -(~momentArms * s.getQDot());
    SimTK_ASSERT4_ALWAYS(
        std::abs(lengthDot - expectedLengthDot) < 1e-9,
        "%s failed: expected lengthDot (=%f) from the moment arms does not "
        "match computed lengthDot (=%f), with error %e",
        testCase.c_str(),
        expectedLengthDot,
        lengthDot,
        expectedLengthDot - lengthDot);

    // Moment arms match central finite differences of the cable length.
    const Real h = 1e-6;
    for (QIndex qx(0); qx < s.getNQ(); ++qx) {
        State sp = s;
        sp.updQ()[qx] += h;
        system.realize(sp, Stage::Position);
        const Real lengthPlus = cable.calcLength(sp);

        State sm = s;
        sm.updQ()[qx] -= h;
        system.realize(sm, Stage::Position);
        const Real lengthMinus = cable.calcLength(sm);

        const Real expectedMomentArm = -(lengthPlus - lengthMinus) / (2. * h);
        const Real gotMomentArm = cable.calcMomentArmIgnoringConstraints(s, qx);
        SimTK_ASSERT_ALWAYS(
            gotMomentArm == momentArms[qx],
            "calcMomentArmIgnoringConstraints() does not match "
            "calcMomentArmsIgnoringConstraints().");
        SimTK_ASSERT5_ALWAYS(
            std::abs(gotMomentArm - expectedMomentArm) < 1e-6,
            "%s failed: expected moment arm (=%f) for q%i does not match "
            "computed moment arm (=%f), with error %e",
            testCase.c_str(),
            expectedMomentArm,
            static_cast<int>(qx),
            gotMomentArm,
            expectedMomentArm - gotMomentArm);
    }
}

// A cable spanning two pin joints (u = qdot), wrapping over a sphere and an
// ellipsoid.
void testCableMomentArmsPinJoints()
{
    // Create the system.
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    CableSubsystem cables(system);

    Body::Rigid aBody(MassProperties(1., Vec3(0), Inertia(1)));
    MobilizedBody::Pin firstBody(
        matter.Ground(),
        Transform(),
        aBody,
        Transform(Vec3(0., 1., 0.)));
    MobilizedBody::Pin secondBody(
        firstBody,
        Transform(Vec3(0., -1., 0.)),
        aBody,
        Transform(Vec3(0., 1., 0.)));

    // Construct a new cable.
    CableSpan cable(
        cables,
        matter.Ground(),
        Vec3(0.1, 1., 0.),
        secondBody,
        Vec3(0.1, -1., 0.));

    // Obstacles centered at the joints.
    cable.addObstacle(
        firstBody,
        Transform(Vec3(0., 1., 0.)),
        std::shared_ptr<ContactGeometry>(new ContactGeometry::Sphere(0.25)),
        Vec3(0.25, 0., 0.));

    cable.addObstacle(
        secondBody,
        Transform(Vec3(0., 1., 0.)),
        std::shared_ptr<ContactGeometry>(
            new ContactGeometry::Ellipsoid(Vec3{0.3, 0.2, 0.2})),
        Vec3(0.3, 0., 0.));

    assertMomentArms(
        "testCableMomentArmsPinJoints",
        system,
        cable,
        [&](State& s) {
            firstBody.setQ(s, 0.1);
            secondBody.setQ(s, -0.2);
        },
        [&](State& s) {
            firstBody.setU(s, 1.);
            secondBody.setU(s, -2.);
        });
}

// A cable spanning a ball joint parameterized with Euler angles, whose
// generalized speeds are angular velocity components (u != qdot), wrapping
// over a sphere and passing through a via point.
void testCableMomentArmsBallJoint()
{
    // Create the system.
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    CableSubsystem cables(system);

    Body::Rigid aBody(MassProperties(1., Vec3(0), Inertia(1)));
    MobilizedBody::Ball aMovingBody(
        matter.Ground(),
        Transform(),
        aBody,
        Transform(Vec3(0., 1., 0.)));

    // Construct a new cable.
    CableSpan cable(
        cables,
        matter.Ground(),
        Vec3(0.1, 1., 0.05),
        aMovingBody,
        Vec3(0.1, -1., -0.05));

    // Obstacle centered at the joint.
    cable.addObstacle(
        aMovingBody,
        Transform(Vec3(0., 1., 0.)),
        std::shared_ptr<ContactGeometry>(new ContactGeometry::Sphere(0.25)),
        Vec3(0.25, 0., 0.));

    cable.addViaPoint(aMovingBody, Vec3(0.15, 0., 0.));

    // Use Euler angles for the ball joint, so that the moment arms are with
    // respect to three generalized coordinates (the fourth q, which is unused
    // with Euler angles, has a zero moment arm). The large rotation about the
    // Y axis, which is roughly along the cable, keeps the cable in contact
    // with the sphere.
    const Vec3 q(0.1, 0.8, -0.1);
    const Vec3 u(1., -2., 3.);
    const auto setQ = [&](State& s) {
        matter.setUseEulerAngles(s, true);
        system.realizeModel(s);
        aMovingBody.setQFromVector(s, Vector(q));
    };
    const auto setU = [&](State& s) { aMovingBody.setU(s, u); };

    // Check that u != qdot for the chosen configuration.
    system.realizeTopology();
    State s = system.getDefaultState();
    setQ(s);
    setU(s);
    system.realize(s, Stage::Velocity);
    SimTK_ASSERT_ALWAYS(
        (s.getQDot() - s.getU()).normRMS() > 0.1,
        "testCableMomentArmsBallJoint failed: expected u != qdot");

    assertMomentArms(
        "testCableMomentArmsBallJoint", system, cable, setQ, setU);
}

// Central finite difference of the cable length along a motion in which the
// given generalized coordinates change at the given rates.
Real calcLengthDerivative(
    const MultibodySystem& system,
    const CableSpan& cable,
    const State& s,
    const Array_<std::pair<QIndex, Real>>& rates)
{
    const Real h = 1e-6;
    Real lengths[2];
    for (int k = 0; k < 2; ++k) {
        State sk = s;
        for (const auto& rate : rates) {
            sk.updQ()[rate.first] += (k == 0 ? h : -h) * rate.second;
        }
        system.realize(sk, Stage::Position);
        lengths[k] = cable.calcLength(sk);
    }
    return (lengths[0] - lengths[1]) / (2. * h);
}

// Check calcMomentArm() for coordinates coupled via a constraint, q1 = 0.5 * q0,
// between two pin joints (u = qdot). A constraint locking q0 must be disabled
// in the State passed to calcMomentArm() for the moment arm with respect to q0
// to be defined.
void testCableMomentArmsCoupledCoordinates()
{
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    CableSubsystem cables(system);

    Body::Rigid aBody(MassProperties(1., Vec3(0), Inertia(1)));
    MobilizedBody::Pin firstBody(
        matter.Ground(),
        Transform(),
        aBody,
        Transform(Vec3(0., 1., 0.)));
    MobilizedBody::Pin secondBody(
        firstBody,
        Transform(Vec3(0., -1., 0.)),
        aBody,
        Transform(Vec3(0., 1., 0.)));

    CableSpan cable(
        cables,
        matter.Ground(),
        Vec3(0.3, 0.5, 0.),
        secondBody,
        Vec3(0.2, -0.5, 0.));
    cable.addViaPoint(firstBody, Vec3(0.3, 0., 0.));

    // q1 - 0.5 * q0 = 0.
    Constraint::CoordinateCoupler coupler(
        matter,
        new Function::Linear(Vector(Vec3(-0.5, 1., 0.))),
        Array_<MobilizedBodyIndex>{firstBody.getMobilizedBodyIndex(),
            secondBody.getMobilizedBodyIndex()},
        Array_<MobilizerQIndex>{MobilizerQIndex(0), MobilizerQIndex(0)});
    Constraint::PrescribedMotion lock(
        matter,
        new Function::Constant(0.3, 1),
        firstBody,
        MobilizerQIndex(0));
    lock.setDisabledByDefault(true);

    system.realizeTopology();
    State s = system.getDefaultState();
    firstBody.setQ(s, 0.3);
    secondBody.setQ(s, 0.15);
    system.realize(s, Stage::Velocity);

    const QIndex q0 = firstBody.getFirstQIndex(s);
    const QIndex q1 = secondBody.getFirstQIndex(s);
    const Real expected0 = -calcLengthDerivative(system, cable, s,
        {{q0, 1.}, {q1, 0.5}});
    const Real expected1 = -calcLengthDerivative(system, cable, s,
        {{q0, 2.}, {q1, 1.}});
    const Real got0 = cable.calcMomentArm(s, q0);
    const Real got1 = cable.calcMomentArm(s, q1);
    SimTK_ASSERT2_ALWAYS(std::abs(got0 - expected0) < 1e-6,
        "testCableMomentArmsCoupledCoordinates failed: expected moment arm %f "
        "for q0, got %f", expected0, got0);
    SimTK_ASSERT2_ALWAYS(std::abs(got1 - expected1) < 1e-6,
        "testCableMomentArmsCoupledCoordinates failed: expected moment arm %f "
        "for q1, got %f", expected1, got1);

    // The coupling matters.
    Vector momentArms;
    cable.calcMomentArmsIgnoringConstraints(s, momentArms);
    SimTK_ASSERT_ALWAYS(std::abs(momentArms[q0] - got0) > 1e-3,
        "testCableMomentArmsCoupledCoordinates failed: coupling is negligible");

    // With q0 locked, its moment arm is only defined if the lock is disabled
    // in the State passed to calcMomentArm().
    lock.enable(s);
    system.realize(s, Stage::Velocity);
    bool threw = false;
    try {
        cable.calcMomentArm(s, q0);
    } catch (const std::exception&) {
        threw = true;
    }
    SimTK_ASSERT_ALWAYS(threw,
        "testCableMomentArmsCoupledCoordinates failed: expected an exception "
        "for a locked coordinate");
    State workingState = s;
    lock.disable(workingState);
    system.realize(workingState, Stage::Velocity);
    const Real gotLocked = cable.calcMomentArm(workingState, q0);
    SimTK_ASSERT2_ALWAYS(std::abs(gotLocked - expected0) < 1e-6,
        "testCableMomentArmsCoupledCoordinates failed: expected moment arm %f "
        "for locked q0 with the lock disabled, got %f", expected0, gotLocked);
}

// Check calcMomentArm() for a ball joint parameterized with Euler angles
// (u != qdot), in which N is not diagonal, so coupling one Euler angle must not
// move the others. Three couplings are checked:
//   0: qPin = 0.5 * qBall1.
//   1: qPin = 0.5 * qBall0.
//   2: qBall1 is locked at 0.4, and qBall2 = -qBall0 / sin(0.4) + constant.
// Coordinates that are not coupled must be held fixed.
void testCableMomentArmsCoupledBallJoint()
{
    for (int coupling = 0; coupling < 3; ++coupling) {
        MultibodySystem system;
        SimbodyMatterSubsystem matter(system);
        CableSubsystem cables(system);

        Body::Rigid aBody(MassProperties(1., Vec3(0), Inertia(1)));
        MobilizedBody::Ball ballBody(
            matter.Ground(),
            Transform(),
            aBody,
            Transform(Vec3(0., 1., 0.)));
        MobilizedBody::Pin pinBody(
            ballBody,
            Transform(Vec3(0., -1., 0.)),
            aBody,
            Transform(Vec3(0., 1., 0.)));

        CableSpan cable(
            cables,
            matter.Ground(),
            Vec3(0.3, 0.5, 0.1),
            pinBody,
            Vec3(0.2, -0.5, -0.1));
        cable.addViaPoint(ballBody, Vec3(0.3, 0., 0.05));

        const Vec3 qBall0(0.3, 0.4, -0.5);
        const Real sinQBall1 = std::sin(qBall0[1]);
        const Array_<MobilizedBodyIndex> ballAndPin{
            ballBody.getMobilizedBodyIndex(), pinBody.getMobilizedBodyIndex()};
        if (coupling == 0) {
            // qPin - 0.5 * qBall1 = 0.
            Constraint::CoordinateCoupler(
                matter,
                new Function::Linear(Vector(Vec3(-0.5, 1., 0.))),
                ballAndPin,
                Array_<MobilizerQIndex>{MobilizerQIndex(1),
                    MobilizerQIndex(0)});
        } else if (coupling == 1) {
            // qPin - 0.5 * qBall0 = 0.
            Constraint::CoordinateCoupler(
                matter,
                new Function::Linear(Vector(Vec3(-0.5, 1., 0.))),
                ballAndPin,
                Array_<MobilizerQIndex>{MobilizerQIndex(0),
                    MobilizerQIndex(0)});
        } else {
            // qBall1 = 0.4.
            Constraint::PrescribedMotion(
                matter,
                new Function::Constant(qBall0[1], 1),
                ballBody,
                MobilizerQIndex(1));
            // qBall0 / sin(0.4) + qBall2 - constant = 0.
            Constraint::CoordinateCoupler(
                matter,
                new Function::Linear(Vector(Vec3(1. / sinQBall1, 1.,
                    -(qBall0[0] / sinQBall1 + qBall0[2])))),
                Array_<MobilizedBodyIndex>{ballBody.getMobilizedBodyIndex(),
                    ballBody.getMobilizedBodyIndex()},
                Array_<MobilizerQIndex>{MobilizerQIndex(0),
                    MobilizerQIndex(2)});
        }

        system.realizeTopology();
        State s = system.getDefaultState();
        matter.setUseEulerAngles(s, true);
        system.realizeModel(s);
        ballBody.setQFromVector(s, Vector(qBall0));
        pinBody.setQ(s, coupling == 1 ? 0.5 * qBall0[0] : 0.2);
        system.realize(s, Stage::Velocity);

        const QIndex qb0 = ballBody.getFirstQIndex(s);
        const QIndex qb1(qb0 + 1);
        const QIndex qb2(qb0 + 2);
        const QIndex qPin = pinBody.getFirstQIndex(s);
        struct Case {
            QIndex qx;
            Array_<std::pair<QIndex, Real>> rates;
        };
        Array_<Case> cases;
        if (coupling == 0) {
            cases = {
                {qb0, {{qb0, 1.}}},
                {qb1, {{qb1, 1.}, {qPin, 0.5}}},
                {qb2, {{qb2, 1.}}},
                {qPin, {{qb1, 2.}, {qPin, 1.}}},
            };
        } else if (coupling == 1) {
            cases = {
                {qb0, {{qb0, 1.}, {qPin, 0.5}}},
                {qb1, {{qb1, 1.}}},
                {qb2, {{qb2, 1.}}},
                {qPin, {{qb0, 2.}, {qPin, 1.}}},
            };
        } else {
            cases = {
                {qb0, {{qb0, 1.}, {qb2, -1. / sinQBall1}}},
                {qb2, {{qb0, -sinQBall1}, {qb2, 1.}}},
                {qPin, {{qPin, 1.}}},
            };
        }
        for (const Case& c : cases) {
            const Real expected =
                -calcLengthDerivative(system, cable, s, c.rates);
            const Real got = cable.calcMomentArm(s, c.qx);
            SimTK_ASSERT4_ALWAYS(std::abs(got - expected) < 1e-6,
                "testCableMomentArmsCoupledBallJoint failed for coupling %i: "
                "expected moment arm %f for q%i, got %f", coupling, expected,
                (int)c.qx, got);
        }
    }
}

// Check calcMomentArm() for coordinates coupled via a nonholonomic constraint.
// A wheel of radius R rolls without slipping along the ground: its center
// translates along x (slider coordinate qx) and it rotates about z (pin
// coordinate qTheta), with xdot + R * thetadot = 0 enforced by a NoSlip1D
// constraint at the contact point.
void testCableMomentArmsRollingWheel()
{
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    CableSubsystem cables(system);

    const Real radius = 0.5;
    Body::Rigid aBody(MassProperties(1., Vec3(0), Inertia(1)));
    MobilizedBody::Slider axle(
        matter.Ground(),
        Transform(Vec3(0., radius, 0.)),
        aBody,
        Transform());
    MobilizedBody::Pin wheel(axle, Transform(), aBody, Transform());

    CableSpan cable(
        cables,
        matter.Ground(),
        Vec3(-1., 1.5, 0.),
        wheel,
        Vec3(0.3, 0.2, 0.));

    // The material points of the ground and the wheel at the contact point
    // have the same velocity along x in the axle frame.
    Constraint::NoSlip1D noSlip(
        axle,
        Vec3(0., -radius, 0.),
        UnitVec3(1., 0., 0.),
        matter.Ground(),
        wheel);

    system.realizeTopology();
    State s = system.getDefaultState();
    axle.setQ(s, 0.2);
    wheel.setQ(s, 0.4);
    system.realize(s, Stage::Velocity);
    SimTK_ASSERT_ALWAYS(s.getNQErr() == 0 && s.getNUErr() == 1,
        "testCableMomentArmsRollingWheel failed: expected a single "
        "nonholonomic constraint equation");

    const QIndex qx = axle.getFirstQIndex(s);
    const QIndex qTheta = wheel.getFirstQIndex(s);
    struct Case {
        QIndex qx;
        Array_<std::pair<QIndex, Real>> rates;
    };
    const Case cases[] = {
        {qx, {{qx, 1.}, {qTheta, -1. / radius}}},
        {qTheta, {{qx, -radius}, {qTheta, 1.}}},
    };
    for (const Case& c : cases) {
        const Real expected = -calcLengthDerivative(system, cable, s, c.rates);
        const Real got = cable.calcMomentArm(s, c.qx);
        SimTK_ASSERT3_ALWAYS(std::abs(got - expected) < 1e-6,
            "testCableMomentArmsRollingWheel failed: expected moment arm %f "
            "for q%i, got %f", expected, (int)c.qx, got);
    }

    // The coupling matters.
    Vector momentArms;
    cable.calcMomentArmsIgnoringConstraints(s, momentArms);
    SimTK_ASSERT_ALWAYS(
        std::abs(momentArms[qx] - cable.calcMomentArm(s, qx)) > 1e-3,
        "testCableMomentArmsRollingWheel failed: coupling is negligible");
}

// Check calcMomentArm() with a coordinate prescribed as a function of time.
// Three pin joints are coupled via q1 = 0.5 * q0 + 0.5 * q2, and q2 = f(t) is
// prescribed with f'(t) != 0. The prescribed coordinate must be held fixed in
// the coupled motion, ignoring its rate.
void testCableMomentArmsPrescribedMotion()
{
    MultibodySystem system;
    SimbodyMatterSubsystem matter(system);
    CableSubsystem cables(system);

    Body::Rigid aBody(MassProperties(1., Vec3(0), Inertia(1)));
    MobilizedBody::Pin firstBody(
        matter.Ground(),
        Transform(),
        aBody,
        Transform(Vec3(0., 1., 0.)));
    MobilizedBody::Pin secondBody(
        firstBody,
        Transform(Vec3(0., -1., 0.)),
        aBody,
        Transform(Vec3(0., 1., 0.)));
    MobilizedBody::Pin thirdBody(
        secondBody,
        Transform(Vec3(0., -1., 0.)),
        aBody,
        Transform(Vec3(0., 1., 0.)));

    CableSpan cable(
        cables,
        matter.Ground(),
        Vec3(0.3, 0.5, 0.),
        thirdBody,
        Vec3(0.2, -0.5, 0.));
    cable.addViaPoint(firstBody, Vec3(0.3, 0., 0.));
    cable.addViaPoint(secondBody, Vec3(0.25, 0., 0.));

    // q1 - 0.5 * q0 - 0.5 * q2 = 0.
    Constraint::CoordinateCoupler coupler(
        matter,
        new Function::Linear(Vector(Vec4(-0.5, 1., -0.5, 0.))),
        Array_<MobilizedBodyIndex>{firstBody.getMobilizedBodyIndex(),
            secondBody.getMobilizedBodyIndex(),
            thirdBody.getMobilizedBodyIndex()},
        Array_<MobilizerQIndex>{MobilizerQIndex(0), MobilizerQIndex(0),
            MobilizerQIndex(0)});
    // q2 = f(t) = 0.2 * sin(3 * t).
    Constraint::PrescribedMotion prescribed(
        matter,
        new Function::Sinusoid(0.2, 3.),
        thirdBody,
        MobilizerQIndex(0));

    system.realizeTopology();
    State s = system.getDefaultState();
    s.setTime(0.1); // f'(t) = 0.6 * cos(0.3) != 0.
    const Real q2 = 0.2 * std::sin(3. * s.getTime());
    firstBody.setQ(s, 0.3);
    thirdBody.setQ(s, q2);
    secondBody.setQ(s, 0.5 * 0.3 + 0.5 * q2);
    system.realize(s, Stage::Velocity);

    // With q2 held fixed, q0 and q1 move together.
    const QIndex q0 = firstBody.getFirstQIndex(s);
    const QIndex q1 = secondBody.getFirstQIndex(s);
    const QIndex q2Index = thirdBody.getFirstQIndex(s);
    const Real expected0 = -calcLengthDerivative(system, cable, s,
        {{q0, 1.}, {q1, 0.5}});
    const Real got0 = cable.calcMomentArm(s, q0);
    SimTK_ASSERT2_ALWAYS(std::abs(got0 - expected0) < 1e-6,
        "testCableMomentArmsPrescribedMotion failed: expected moment arm %f "
        "for q0, got %f", expected0, got0);

    // The prescribed coordinate cannot move.
    bool threw = false;
    try {
        cable.calcMomentArm(s, q2Index);
    } catch (const std::exception&) {
        threw = true;
    }
    SimTK_ASSERT_ALWAYS(threw,
        "testCableMomentArmsPrescribedMotion failed: expected an exception "
        "for the prescribed coordinate");

    // The prescription matters: with it disabled, q2 also moves.
    State workingState = s;
    prescribed.disable(workingState);
    system.realize(workingState, Stage::Velocity);
    SimTK_ASSERT_ALWAYS(
        std::abs(cable.calcMomentArm(workingState, q0) - got0) > 1e-3,
        "testCableMomentArmsPrescribedMotion failed: prescription is "
        "negligible");
}

int main()
{
    testCableMomentArmsPinJoints();
    testCableMomentArmsBallJoint();
    testCableMomentArmsCoupledCoordinates();
    testCableMomentArmsCoupledBallJoint();
    testCableMomentArmsRollingWheel();
    testCableMomentArmsPrescribedMotion();
}
