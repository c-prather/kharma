/*
 *  File: cylmodes.cpp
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
#include "cylmodes.hpp"

#include "boundaries.hpp"
#include "types.hpp"

TaskStatus SetCylModesImpl(std::shared_ptr<MeshBlockData<Real>>& rc, IndexDomain domain)
{
    auto pmb = rc->GetBlockPointer();
    // ApplyBoundary is invoked over many different packs (fluid boundaries, EMF
    // boundaries with face_ct, solve/GMG boundaries...).  As with the time-analytic
    // Bondi/Hubble boundaries, only act on packs that actually carry the fluid
    // primitives; EMF-only or other partial packs pass through.
    if (!rc->HasVariable("prims.rho"))
        return TaskStatus::complete;
    GridScalar rho = rc->Get("prims.rho").data;
    GridScalar u = rc->Get("prims.u").data;
    GridVector uvec = rc->Get("prims.uvec").data;
    GridVector B = rc->Get("prims.B").data;

    const auto& gparams = pmb->packages.Get("GRMHD")->AllParams();
    CylModesParams par;
    par.rho0 = gparams.Get<Real>("cm_rho0");
    par.p0 = gparams.Get<Real>("cm_p0");
    par.B0 = gparams.Get<Real>("cm_B0");
    par.gam = gparams.Get<Real>("gamma");
    par.amp = gparams.Get<Real>("cm_amp");
    par.phase = gparams.Get<Real>("cm_phase");
    par.k2 = gparams.Get<Real>("cm_k2");
    par.rmax = gparams.Get<Real>("cm_rmax");
    par.prop = gparams.Get<int>("cm_prop");

    // As in the hubble problem: the analytic solution must be sampled at exactly
    // the time each substep lands on, or the time-dependent boundary data is only
    // first-order accurate in time and swamps the errors we're trying to measure.
    // Before the evolution loop (initialization, t=0 output sync) we are at "time".
    const bool in_loop = pmb->packages.Get("Globals")->Param<bool>("in_loop");
    const Real t = (in_loop)
                       ? pmb->packages.Get("Globals")->Param<double>("time_substep_end")
                       : pmb->packages.Get("Globals")->Param<double>("time");

    const auto& G = pmb->coords;

    IndexRange ib = pmb->cellbounds.GetBoundsI(domain);
    IndexRange jb = pmb->cellbounds.GetBoundsJ(domain);
    IndexRange kb = pmb->cellbounds.GetBoundsK(domain);
    pmb->par_for("cylmodes_set", kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
                 KOKKOS_LAMBDA(const int& k, const int& j, const int& i)
        {
            GReal X[GR_DIM];
            G.coord_embed(k, j, i, Loci::center, X);
            Real rho_v, u_v, u1, u2, u3, B1, B2, B3;
            CylModesState(par, X[1], X[2], t, rho_v, u_v, u1, u2, u3, B1, B2, B3);
            rho(k, j, i) = rho_v;
            u(k, j, i) = u_v;
            uvec(V1, k, j, i) = u1;
            uvec(V2, k, j, i) = u2;
            uvec(V3, k, j, i) = u3;
            B(V1, k, j, i) = B1;
            B(V2, k, j, i) = B2;
            B(V3, k, j, i) = B3;
        });

    return TaskStatus::complete;
}

TaskStatus InitializeCylModes(
    std::shared_ptr<MeshBlockData<Real>>& rc, ParameterInput* pin)
{
    auto pmb = rc->GetBlockPointer();

    const Real rho0 = pin->GetOrAddReal("cylmodes", "rho0", 1.0);
    const Real p0 = pin->GetOrAddReal("cylmodes", "p0", 1.0);
    const Real B0 = pin->GetOrAddReal("cylmodes", "B0", 0.1);
    const Real amp = pin->GetOrAddReal("cylmodes", "amp", 1.e-3);
    const Real phase = pin->GetOrAddReal("cylmodes", "phase", 0.0);
    const Real k2 = pin->GetOrAddReal("cylmodes", "k2", 1.0);
    const int prop = pin->GetOrAddInteger("cylmodes", "prop", 1);
    const Real periods = pin->GetOrAddReal("cylmodes", "periods", 1.0);

    const Real gam = pin->GetOrAddReal("GRMHD", "gamma", 5. / 3.);
    const Real rmax = pin->GetReal("parthenon/mesh", "x1max");

    // Check the background equilibrium stays physical on the grid
    const Real p_edge = p0 - B0 * B0 * rmax * rmax;
    if (p_edge <= 0.0) {
        throw std::invalid_argument("cylmodes background pressure p0 - B0^2*x1max^2 = " +
                                    std::to_string(p_edge) + " <= 0; reduce B0 or x1max");
    }

    // Record parameters for the boundary functions, which are called long after
    // init and read them from the (mutable-at-init) GRMHD package
    Params& g_params = pmb->packages.Get("GRMHD")->AllParams();
    if (!g_params.hasKey("cm_rho0")) g_params.Add("cm_rho0", rho0);
    if (!g_params.hasKey("cm_p0")) g_params.Add("cm_p0", p0);
    if (!g_params.hasKey("cm_B0")) g_params.Add("cm_B0", B0);
    if (!g_params.hasKey("cm_amp")) g_params.Add("cm_amp", amp);
    if (!g_params.hasKey("cm_phase")) g_params.Add("cm_phase", phase);
    if (!g_params.hasKey("cm_k2")) g_params.Add("cm_k2", k2);
    if (!g_params.hasKey("cm_rmax")) g_params.Add("cm_rmax", rmax);
    if (!g_params.hasKey("cm_prop")) g_params.Add("cm_prop", prop);

    // Drive both radial boundaries from the analytic solution, at whatever
    // boundary type the parfile requested (the function replaces it)
    auto bound_pkg = pmb->packages.Get<KHARMAPackage>("Boundaries");
    bound_pkg->KBoundaries[BoundaryFace::inner_x1] = SetCylModes<IndexDomain::inner_x1>;
    bound_pkg->KBoundaries[BoundaryFace::outer_x1] = SetCylModes<IndexDomain::outer_x1>;

    // Set the whole grid (including ghosts) to the analytic solution at t=0
    SetCylModes<IndexDomain::entire>(rc);

    // End after `periods` wave periods at the outer boundary
    const Real w_m_out = rho0 + gam * p_edge / (gam - 1.) + B0 * B0 * rmax * rmax;
    const Real omega_out = k2 * B0 / std::sqrt(w_m_out);
    pin->SetReal("parthenon/time", "tlim", periods * 2. * M_PI / omega_out);

    return TaskStatus::complete;
}
