/*
 *  File: cylmodes.hpp
 *
 *  BSD 3-Clause License
 *
 *  Copyright (c) 2026, AFD Group at UIUC
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice, this
 *     list of conditions and the following disclaimer.
 *
 *  2. Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *
 *  3. Neither the name of the copyright holder nor the names of its
 *     contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 *  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 *  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 *  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 *  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 *  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#pragma once

#include <parthenon/parthenon.hpp>

#include "decs.hpp"

using namespace parthenon;

/**
 * Linear MHD modes on a cylindrical (t, r, theta, z) grid -- the cylindrical,
 * 2D-(r,theta) analogue of the mhdmodes problem.
 *
 * The background is an exact equilibrium: a "solid-body twist" magnetic field
 * B^theta = B0 (native), i.e. physical B_phi = B0*r, balanced by a radial
 * pressure profile p(r) = p0 - B0^2 r^2 (dp/dr = -2 B0^2 r = (j x B)_r).
 * The field vanishes on the axis r=0, so the background is regular there.
 *
 * The mode is an Alfven wave polarized along z, propagating in the azimuthal
 * direction with m=|k2| azimuthal wavelength(s):
 *
 *   du_z  = amp*(r/rmax)*cos(k2*theta - prop*omega(r)*t + phase)
 *   dB_z  = -prop*sqrt(w_m(r))*du_z
 *   omega(r) = k2*B0/sqrt(w_m(r)),  w_m = rho + gamma*p/(gamma-1) + B0^2 r^2
 *
 * (The dB_z sign is the eigenmode convention in which crests move in the
 * `prop` direction with this code's primitive-B convention.)
 *
 * The r/rmax amplitude makes the m=1 mode axis-regular: r*cos(theta) is a
 * Cartesian-smooth field.  In these coordinates every metric factor r
 * appearing in the z-momentum and B^z induction equations cancels, so this is
 * an exact linear mode of the equations (nonlinear backreaction is O(amp^2),
 * exactly as in mhdmodes).
 *
 * Both radial boundaries are driven to the analytic solution at the *current
 * substep time* via SetCylModes(), which replaces the registered boundary
 * functions (same pattern as hubble/bondi).  Running the mode around the axis
 * stresses the polar/axis-side boundary and near-axis metric handling: any
 * wake generated there shows up in the L1 norm against the analytic solution.
 *
 * @param prop: propagation direction, +1 => phase (k2*theta - omega*t), crests
 *              move toward increasing theta
 */

struct CylModesParams
{
    Real rho0, p0, B0, gam, amp, phase, k2, rmax;
    int prop;
};

/**
 * Evaluate the analytic background+mode state at (r, theta, t), writing:
 * rho, u, uvec V1..V3, B V1..V3 (all native KHARMA primitives).
 */
KOKKOS_INLINE_FUNCTION void CylModesState(const CylModesParams& par, const Real& r,
    const Real& theta, const Real& t, Real& rho, Real& u, Real& u1, Real& u2, Real& u3,
    Real& B1, Real& B2, Real& B3)
{
    const Real r2 = r * r;
    // Equilibrium pressure/energy profiles (regular on axis)
    const Real p = par.p0 - par.B0 * par.B0 * r2;
    const Real w_m = par.rho0 + par.gam * p / (par.gam - 1.) + par.B0 * par.B0 * r2;

    // Alfven mode: axis-regular (m=1) azimuthal propagation
    const Real omega = par.k2 * par.B0 / m::sqrt(w_m);
    const Real phase = par.k2 * theta - par.prop * omega * t + par.phase;
    const Real amp_r = par.amp * r / par.rmax;
    const Real mode = amp_r * m::cos(phase);

    rho = par.rho0;
    u = p / (par.gam - 1.);
    u1 = 0.;
    u2 = 0.;
    u3 = mode;
    B1 = 0.;
    B2 = par.B0;
    // Sign fixed empirically: with dB^z = +sqrt(w_m) du^z the code propagates
    // the eigenmode toward -theta; minus gives crests moving toward +theta
    B3 = -par.prop * m::sqrt(w_m) * mode;
}

/**
 * Set all primitives on a given domain to the analytic cylindrical mode
 * solution at the current (substep) time, for both initialization and
 * time-dependent boundary conditions.
 */
TaskStatus SetCylModesImpl(std::shared_ptr<MeshBlockData<Real>>& rc, IndexDomain domain);

template<IndexDomain domain>
TaskStatus SetCylModes(std::shared_ptr<MeshBlockData<Real>>& rc, bool coarse = false)
{
    if (coarse) {
        return TaskStatus::complete;
    }
    return SetCylModesImpl(rc, domain);
}

/**
 * Initialize the problem, stash parameters in the GRMHD package, and install
 * SetCylModes() on both radial boundaries.  Sets tlim to `periods` wave periods
 * at the outer boundary.
 */
TaskStatus InitializeCylModes(
    std::shared_ptr<MeshBlockData<Real>>& rc, ParameterInput* pin);
