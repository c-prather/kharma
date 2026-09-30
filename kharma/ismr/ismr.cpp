/*
 *  File: ismr.cpp
 *
 *  BSD 3-Clause License
 *
 *  Copyright (c) 2020, AFD Group at UIUC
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
#include "ismr.hpp"

#include "domain.hpp"
#include "flux.hpp"
#include "flux_functions.hpp"
#include "grmhd_functions.hpp"
#include "inverter.hpp"
#include "kharma.hpp"
#include "reconstruction.hpp"

std::shared_ptr<KHARMAPackage> ISMR::Initialize(ParameterInput *pin, std::shared_ptr<Packages_t>& packages)
{
    auto pkg = std::make_shared<KHARMAPackage>("ISMR");
    Params &params = pkg->AllParams();

    // Parameters
    // TODO add "poles" specifically if we ever support other areas
    uint nlevels = (uint) pin->GetOrAddInteger("ismr", "nlevels", 1);
    params.Add("nlevels", nlevels);
    if (nlevels < 1)
        throw std::runtime_error("Internal SMR requires a positive number of levels!");

    // ISMR cache: not evolved, immediately copied to fluid state after averaging
    // Must be total size of variable list
    using FC = Metadata::FlagCollection;
    FC fluid_vars = FC({Metadata::Conserved, Metadata::Cell, Metadata::Independent});
    int nvar = KHARMA::PackDimension(packages.get(), fluid_vars);
    std::vector<int> s_avg({nvar});
    auto m = Metadata({Metadata::Real, Metadata::Cell, Metadata::Derived, Metadata::OneCopy}, s_avg);
    pkg->AddField("ismr.vars_avg", m);

    // Incompatible with B_FluxCT due to non-local divB, yell
    if (packages->AllPackages().count("B_FluxCT"))
        throw std::runtime_error("Internal SMR is not compatible with Flux-CT magnetic field transport!");
    // Otherwise declare a face temporary
    if (packages->AllPackages().count("B_CT")) {
        m = Metadata({Metadata::Real, Metadata::Face, Metadata::Derived, Metadata::OneCopy});
        pkg->AddField("ismr.fB_avg", m);
    }

    // Incompatible with 2D simulations
    if (pin->GetInteger("parthenon/meshblock", "nx3") == 1)
        throw std::runtime_error("Internal SMR is not compatible with 2D blocks or meshes!");

    bool second_order = pin->GetOrAddBoolean("ismr", "second_order", true);
    params.Add("second_order", second_order);
    if (second_order) {
        pkg->FixFlux = ISMR::FixFlux;
    }

    return pkg;
}

TaskStatus ISMR::DerefinePoles(MeshData<Real> *md)
{
    Flag("ISMR_DerefinePoles");
    // TODO this routine only applies to polar boundaries for now.
    auto pmesh = md->GetMeshPointer();
    const uint nlevels = pmesh->packages.Get("ISMR")->Param<uint>("nlevels");

    // Figure out indices
    const int ng = Globals::nghost;
    for (int iblock=0; iblock < md->NumBlocks(); iblock++) {
        auto& rc = md->GetBlockData(iblock);
        auto pmb = rc->GetBlockPointer();
        PackIndexMap cons_map, cons_map_utop;
        auto vars = rc->PackVariables(std::vector<MetadataFlag>{Metadata::Conserved, Metadata::Cell, Metadata::Independent}, cons_map);
        auto vars_avg = rc->PackVariables(std::vector<std::string>{"ismr.vars_avg"});
        auto vars_utop = rc->PackVariables(std::vector<MetadataFlag>{Metadata::Conserved, Metadata::Cell}, cons_map_utop);
        const int nvar = vars.GetDim(4);
        for (int i = 0; i < BOUNDARY_NFACES; i++) {
            BoundaryFace bface = (BoundaryFace) i;
            auto bdir = KBoundaries::BoundaryDirection(bface);
            auto domain = KBoundaries::BoundaryDomain(bface);
            auto binner = KBoundaries::BoundaryIsInner(bface);
            if (bdir == X2DIR && KBoundaries::IsPhysicalBoundary(pmb, bface)) {
                // indices
                IndexRange3 bCC = KDomain::GetRange(rc, IndexDomain::interior, CC);
                // last physical face
                const int j_f = (binner) ? bCC.js : bCC.je + 1;
                // start of the lowest level of derefinement
                const int jps = (binner) ? j_f + (nlevels - 1) : j_f - (nlevels - 1);
                // Range of x2 to be de-refined
                const IndexRange j_p = IndexRange{(binner) ? j_f : jps, (binner) ? jps : j_f};

                // TODO the following could be done in 1 kernel w/nested parallelism
                // fluid variables average
                pmb->par_for("DerefinePoles_avg_fluid", 0, nvar-1, bCC.ks, bCC.ke, j_p.s, j_p.e, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i) {
                        const int coarse_cell_len = m::pow(2, ((binner) ? jps - j : j - jps) + 1);
                        // cell center
                        const int j_c = j + ((binner) ? 0 : -1);
                        // this fine cell's k-index within the coarse cell
                        const int k_fine = (k - ng) % coarse_cell_len;
                        // starting k-index of the coarse cell
                        const int k_start = k - k_fine;

                        // average each var over next `coarse_cell_len` cells
                        // Lots of repeated ops but we don't care, this is applied over a small region
                        Real avg = 0.;
                        for (int ktemp = 0; ktemp < coarse_cell_len; ++ktemp)
                            avg += vars(v, k_start + ktemp, j_c, i);
                        avg /= coarse_cell_len;
                        vars_avg(v, k, j_c, i) = avg;
                    }
                );
                // fluid variables write
                pmb->par_for("DerefinePoles_write_fluid", 0, nvar-1, bCC.ks, bCC.ke, j_p.s, j_p.e, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i) {
                        const int j_c = j + ((binner) ? 0 : -1); // cell center
                        vars(v, k, j_c, i) = vars_avg(v, k, j_c, i);
                    }
                );

                // UtoP for the GRMHD variables
                PackIndexMap prims_map;
                auto P = rc->PackVariables(std::vector<MetadataFlag>{Metadata::GetUserFlag("Primitive"), Metadata::Cell}, prims_map);
                VarMap m_u(cons_map_utop, true), m_p(prims_map, false);
                const auto& G = pmb->coords;
                const Real gam = pmb->packages.Get("GRMHD")->Param<Real>("gamma");
                const Floors::Prescription floors = pmb->packages.Get("Floors")->Param<Floors::Prescription>("prescription");
                pmb->par_for("DerefinePoles_UtoP", bCC.ks, bCC.ke, j_p.s, j_p.e, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &k, const int &j, const int &i) {
                        const int j_c = j + ((binner) ? 0 : -1); // cell center
                        // The usual inverter is not EMHD-aware, so it's going to dump all of T into the
                        // ideal GRMHD fluid variables
                        Inverter::u_to_p<Inverter::Type::kastaun>(G, vars_utop, m_u, gam, k, j_c, i, P, m_p,
                                                                  Loci::center, 8, 1e-8, false);
                        // Consistent with that, we zero out the EMHD extra variables.  This switches theories to
                        // evolving ideal GRMHD in ISMR region, but conserves the components of T themselves
                        if (m_u.Q >= 0) vars_utop(m_u.Q, k, j_c, i) = 0.;
                        if (m_p.Q >= 0) P(m_p.Q, k, j_c, i) = 0.;
                        if (m_u.DP >= 0) vars_utop(m_u.DP, k, j_c, i) = 0.;
                        if (m_p.DP >= 0) P(m_p.DP, k, j_c, i) = 0.;
                    }
                );
                // TODO there SHOULD be no need for floors here. Should test or prove this is always true
            }
        }
    }
    EndFlag();
    return TaskStatus::complete;
}

// Define our own MinMod again for prolongation
KOKKOS_FORCEINLINE_FUNCTION
Real GradMinMod(const Real fc, const Real fm, const Real fp, const Real dxm,
                const Real dxp, Real &gxm, Real &gxp) {
  gxm = (fc - fm) / dxm;
  gxp = (fp - fc) / dxp;
  return 0.5 * (SIGN(gxm) + SIGN(gxp)) * std::min(std::abs(gxm), std::abs(gxp));
}

// We're probably less than 5 winds back, and a block is not >1/10 of int_max,
// so we're cutting corners here
KOKKOS_FORCEINLINE_FUNCTION
int wrap(const int k, const int interior_len, const int ng) {
    return ((k - ng + 10*interior_len) % interior_len) + ng;
}

TaskStatus ISMR::FixFlux(MeshData<Real> *md)
{
    Flag("ISMR_FixFlux");
    // TODO this routine only applies to polar boundaries for now.
    auto pmesh = md->GetMeshPointer();
    const uint nlevels = pmesh->packages.Get("ISMR")->Param<uint>("nlevels");
    const int ng = Globals::nghost;

    // We must calculate in each row the "real" fluxes,  with prolongation and
    // restriction at second order, and flux corrections between
    // fine and coarse cells.
    // We must then "emulate" this behavior in the fine cells in order to leave
    // the rest of the kernels alone.


    // Iterate through blocks and select for X2 physical boundaries
    for (int iblock=0; iblock < md->NumBlocks(); iblock++) {
        auto& rc = md->GetBlockData(iblock);
        auto pmb = rc->GetBlockPointer();

        for (int i = 0; i < BOUNDARY_NFACES; i++) {
            BoundaryFace bface = (BoundaryFace) i;
            auto bdir = KBoundaries::BoundaryDirection(bface);
            auto domain = KBoundaries::BoundaryDomain(bface);
            auto binner = KBoundaries::BoundaryIsInner(bface);
            if (bdir == X2DIR && KBoundaries::IsPhysicalBoundary(pmb, bface)) {
                // indices
                IndexRange3 bCC = KDomain::GetRange(rc, IndexDomain::interior, CC);
                // last physical face
                const int j_f = (binner) ? bCC.js: bCC.je + 1;
                // start of the lowest level of derefinement
                const int jps = (binner) ? j_f + nlevels : j_f - nlevels ;
                // Range of x2 *faces* to be calculated
                const IndexRange j_p = IndexRange{(binner) ? j_f : jps, (binner) ? jps : j_f};
                const int interior_len = bCC.ke - bCC.ks + 1;

                PackIndexMap prims_map, cons_map;
                // Pack w/B to match indices with the `Flux.X` below
                auto &F = rc->PackVariablesAndFluxes({Metadata::WithFluxes}, cons_map);
                // Going to need the primitive vars
                std::vector<MetadataFlag> prims_flags = {Metadata::GetUserFlag("Primitive"), Metadata::Cell};
                const auto& P_all = rc->PackVariables(prims_flags, prims_map);
                const VarMap m_u(cons_map, true), m_p(prims_map, false);

                // And a ton of other stuff
                // But we're modifying the live temporaries, and eventually fluxes, here
                const auto& Pl_all = rc->PackVariables(std::vector<std::string>{"Flux.Pl"});
                const auto& Pr_all = rc->PackVariables(std::vector<std::string>{"Flux.Pr"});
                const auto& Ul_all = rc->PackVariables(std::vector<std::string>{"Flux.Ul"});
                const auto& Ur_all = rc->PackVariables(std::vector<std::string>{"Flux.Ur"});
                const auto& Fl_all = rc->PackVariables(std::vector<std::string>{"Flux.Fl"});
                const auto& Fr_all = rc->PackVariables(std::vector<std::string>{"Flux.Fr"});
                // I assume we should update cmax/cmin. Else we should use the old ones, so
                const auto& cmax  = rc->PackVariables(std::vector<std::string>{"Flux.cmax"});
                const auto& cmin  = rc->PackVariables(std::vector<std::string>{"Flux.cmin"});

                const EMHD::EMHD_parameters& emhd_params = EMHD::GetEMHDParameters(pmb->packages);
                const Real gam = pmb->packages.Get("GRMHD")->Param<Real>("gamma");
                const auto& G = pmb->coords;
                const int nvar = F.GetDim(4);

                // Cells corresponding to our range of faces end one index earlier!
                pmb->par_for("ISMR_fluxes_big3", bCC.ks, bCC.ke + 1, j_p.s, j_p.e - 1, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &k, const int &j, const int &i) {
                        // Inner cells must match their *outside* fluxes
                        const int our_cell_len = m::min((int) m::pow(2, ((binner) ? jps - (j + 1) : j - jps) + 1), interior_len);

                        // we always run over the interior only, so this is valid
                        // TODO reorganize for less for loops
                        if ((k-ng) % our_cell_len == 0) {
                            const Loci& loc = Loci::face3;
                            const int dir = 3;
                            FourVectors Dtmp;
                            Real cmaxL, cminL, cmaxR, cminR;

                            // Reconstruction for X3
                            const int k_right = wrap(k + our_cell_len, interior_len, ng);
                            const int k_left = wrap(k - our_cell_len, interior_len, ng);
                            const int k_left2 = wrap(k - 2*our_cell_len, interior_len, ng);
                            Real tmp;
                            PLOOP {
                                KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                    0., P_all(ip, k_left2, j, i), P_all(ip, k_left, j, i), P_all(ip, k, j, i), 0.,
                                    tmp, Pl_all(ip, k, j, i));
                                KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                    0., P_all(ip, k_left, j, i), P_all(ip, k, j, i), P_all(ip, k_right, j, i), 0.,
                                    Pr_all(ip, k, j, i), tmp);
                            }

                            // Left
                            GRMHD::calc_4vecs(G, Pl_all, m_p, k, j, i, loc, Dtmp);
                            Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, gam, k, j, i, 0, Ul_all, m_u, loc);
                            Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, gam, k, j, i, dir, Fl_all, m_u, loc);
                            // Magnetosonic speeds
                            Flux::vchar_global(G, Pl_all, m_p, Dtmp, gam, emhd_params, k, j, i, loc, dir, cmaxL, cminL);
                            // Record speeds
                            cmax(dir-1, k, j, i) = m::max(0., cmaxL);
                            cmin(dir-1, k, j, i) = m::min(0., cminL);

                            // Right
                            GRMHD::calc_4vecs(G, Pr_all, m_p, k, j, i, loc, Dtmp);
                            Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, gam, k, j, i, 0, Ur_all, m_u, loc);
                            Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, gam, k, j, i, dir, Fr_all, m_u, loc);
                            // Magnetosonic speeds
                            Flux::vchar_global(G, Pr_all, m_p, Dtmp, gam, emhd_params, k, j, i, loc, dir, cmaxR, cminR);

                            // Reset cmax/cmin based on our flux
                            cmax(dir-1, k, j, i) =  m::max(cmax(dir-1, k, j, i), cmaxR);
                            cmin(dir-1, k, j, i) = -m::min(cmin(dir-1, k, j, i), cminR);

                            // Use LLF flux
                            PLOOP F.flux(X3DIR, ip, k, j, i) =
                                    Flux::llf(Fl_all(ip, k, j, i), Fr_all(ip, k, j, i),
                                                cmax(dir-1, k, j, i), cmin(dir-1, k, j, i),
                                                Ul_all(ip, k, j, i), Ur_all(ip, k, j, i));
                        }
                    }
                );

                pmb->par_for("ISMR_clearP", 0, nvar-1, bCC.ks, bCC.ke + 1, bCC.js, bCC.je + 1, bCC.is, bCC.ie + 1,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i) {
                        Pl_all(v, k, j, i) = 0.;
                        Pr_all(v, k, j, i) = 0.;
                        Ul_all(v, k, j, i) = 0.;
                        Ur_all(v, k, j, i) = 0.;
                        Fl_all(v, k, j, i) = 0.;
                        Fr_all(v, k, j, i) = 0.;
                    }
                );

                // Iterate over faces to replace: from polar face (in case of excision) to outer face
                // of the last refinement row
                pmb->par_for("ISMR_fluxes_2", bCC.ks, bCC.ke, j_p.s, j_p.e, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &k, const int &j, const int &i) {
                        const int our_cell_len = m::min((int) m::pow(2, ((binner) ? jps - j : j - jps) + 1), interior_len);

                        // For each cell and its face on the larger/inner side,
                        // stopping at the last large cell...
                        if ((k-ng) % our_cell_len == 0) {
                            // COMMON VALUES

                            // These are *cells*.  Correct for sides of the face
                            const int j_coarse = (binner) ? j - 2 : j + 1;
                            const int j_cell   = (binner) ? j - 1 : j;
                            const int j_fine   = (binner) ? j     : j - 1;
                            const int j_fine2  = (binner) ? j + 1 : j - 2;

                            // RECONSTRUCT FOR LARGE/OUTWARD FLUX
                            // Prolongate the row inside us w/minmod
                            // TODO does this do anything right in ghosts?
                            // IN == COARSE, TOWARD POLE
                            // OUT == FINE, TOWARD DOMAIN
                            const int coarse_cell_len = m::min((int) m::pow(2, ((binner) ? jps - j : j - jps) + 2), interior_len);
                            // ALLOW these lengths to be 0, which will result in averaging zones with themselves
                            // All loops are taken over max(len, 1) to avoid infinite loops
                            const int fine_cell_len = m::min((int) m::pow(2, (binner) ? jps - j : j - jps), interior_len);
                            const int fine2_cell_len = m::min((int) m::pow(2, ((binner) ? jps - j : j - jps) - 1), interior_len);

                            // RECONSTRUCT LARGE
                            PLOOP {
                                Real gx3m_coarse, gx3p_coarse;
                                Real gx3c_coarse =
                                    GradMinMod(P_all(ip, k, j_coarse, i), P_all(ip, wrap(k - coarse_cell_len, interior_len, ng), j_coarse, i),
                                                    P_all(ip, wrap(k + coarse_cell_len, interior_len, ng), j_coarse, i),
                                                    coarse_cell_len * G.Dxc<3>(),
                                                    coarse_cell_len * G.Dxc<3>(), gx3m_coarse, gx3p_coarse);
                                if constexpr (1) { // If we're using minmod...
                                    gx3m_coarse = gx3c_coarse;
                                    gx3p_coarse = gx3c_coarse;
                                }

                                // Interpolate to left or right half-cell center of large cell,
                                // half our length regardless of coarseness
                                Real p_coarse = ((k-ng) % coarse_cell_len == 0) ?
                                            P_all(ip, k, j_coarse, i) - gx3m_coarse * our_cell_len/2.0 * G.Dxc<3>() :
                                            P_all(ip, k, j_coarse, i) + gx3p_coarse * our_cell_len/2.0 * G.Dxc<3>();

                                // Restrict the row outside us
                                Real p_fine = 0.5 * (P_all(ip, k, j_fine, i) +
                                                    P_all(ip, wrap(k + fine_cell_len, interior_len, ng), j_fine, i));

                                // Double-restrict the row two outside us
                                // Phrased like this to fall back to single-restriction if fine2_cell_len == 0
                                Real p_fine2 = 0.25 * (P_all(ip, k, j_fine2, i)
                                                    + P_all(ip, wrap(k + fine2_cell_len, interior_len, ng), j_fine2, i)
                                                    + P_all(ip, wrap(k + fine_cell_len, interior_len, ng), j_fine2, i)
                                                    + P_all(ip, wrap(k + fine_cell_len + fine2_cell_len, interior_len, ng), j_fine2, i));


                                Real tmp;
                                // Reconstruct at the *face*, j
                                // Rightward reconstructed flux (vs zone center) is on the left side of the zone *face*,
                                // so we swap the sense of right & left here when assigning to the face-centered fluxes
                                // Pl, Pr
                                if (binner) {
                                    // Inner edge: outward is right
                                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                        0., p_coarse, P_all(ip, k, j_cell, i), p_fine, 0., tmp, Pl_all(ip, k, j, i));
                                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                        0., P_all(ip, k, j_cell, i), p_fine, p_fine2, 0., Pr_all(ip, k, j, i), tmp);
                                } else {
                                    // Outer edge: outward is left
                                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                        0., p_fine2, p_fine, P_all(ip, k, j_cell, i), 0., tmp, Pl_all(ip, k, j, i));
                                    KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                        0., p_fine, P_all(ip, k, j_cell, i), p_coarse, 0., Pr_all(ip, k, j, i), tmp);
                                }
                            }

                            // FLUX LARGE
                            // Find the Riemann-solved and corrected flux through face j
                            FourVectors Dtmp;
                            Real large_flux[10]; // TODO resize or set max variables that will actually exist
                            Real right_small_flux[10];
                            Real left_small_flux[10];
                            // TODO HARDCODE
                            const Loci& loc = Loci::face2;
                            const int dir = 2;
                            {
                                // -> calculate the outward flux (LR, Riemann solve)
                                // Left
                                GRMHD::calc_4vecs(G, Pl_all, m_p, k, j, i, loc, Dtmp);
                                Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, gam, k, j, i, 0, Ul_all, m_u, loc);
                                Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, gam, k, j, i, dir, Fl_all, m_u, loc);
                                // Magnetosonic speeds
                                Real cmaxL, cminL;
                                Flux::vchar_global(G, Pl_all, m_p, Dtmp, gam, emhd_params, k, j, i, loc, dir, cmaxL, cminL);
                                // Record speeds
                                cmax(dir-1, k, j, i) = m::max(0., cmaxL);
                                cmin(dir-1, k, j, i) = m::min(0., cminL);

                                // Right
                                GRMHD::calc_4vecs(G, Pr_all, m_p, k, j, i, loc, Dtmp);
                                Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, gam, k, j, i, 0, Ur_all, m_u, loc);
                                Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, gam, k, j, i, dir, Fr_all, m_u, loc);
                                // Magnetosonic speeds
                                Real cmaxR, cminR;
                                Flux::vchar_global(G, Pr_all, m_p, Dtmp, gam, emhd_params, k, j, i, loc, dir, cmaxR, cminR);

                                // Reset cmax/cmin based on our flux
                                cmax(dir-1, k, j, i) =  m::max(cmax(dir-1, k, j, i), cmaxR);
                                cmin(dir-1, k, j, i) = -m::min(cmin(dir-1, k, j, i), cminR);

                                // Use LLF flux
                                PLOOP {
                                    large_flux[ip] = Flux::llf(Fl_all(ip, k, j, i), Fr_all(ip, k, j, i),
                                                                cmax(dir-1, k, j, i), cmin(dir-1, k, j, i),
                                                                Ul_all(ip, k, j, i), Ur_all(ip, k, j, i));
                                }
                            }


                            // RECONSTRUCT SMALL
                            PLOOP {
                                // RECONSTRUCT FOR SMALL/INWARD FLUXES (2, one in from each outer cell)
                                for (int comp_k = k; comp_k < k + our_cell_len; comp_k += m::max(fine_cell_len, 1)) {

                                    Real gx3m_coarse, gx3p_coarse;
                                    Real gx3c_coarse =
                                        GradMinMod(P_all(ip, k, j_coarse, i), P_all(ip, wrap(k - coarse_cell_len, interior_len, ng), j_coarse, i),
                                                        P_all(ip, wrap(k + coarse_cell_len, interior_len, ng), j_coarse, i),
                                                        coarse_cell_len * G.Dxc<3>(),
                                                        coarse_cell_len * G.Dxc<3>(), gx3m_coarse, gx3p_coarse);
                                    if constexpr (1) { // If we're using minmod...
                                        gx3m_coarse = gx3c_coarse;
                                        gx3p_coarse = gx3c_coarse;
                                    }

                                    // Interpolate to the correct *quarter-cell* center of large cell,
                                    // using the slope we already computed
                                    Real p_coarse = ((comp_k-ng) % coarse_cell_len == 0) ?
                                                (((comp_k-ng) % our_cell_len == 0) ?
                                                    P_all(ip, comp_k, j_coarse, i) - gx3m_coarse * 3*fine_cell_len/2.0 * G.Dxc<3>() :
                                                    P_all(ip, comp_k, j_coarse, i) - gx3m_coarse * fine_cell_len/2.0 * G.Dxc<3>()) :
                                                (((comp_k-ng) % our_cell_len == 0) ?
                                                    P_all(ip, comp_k, j_coarse, i) + gx3p_coarse * fine_cell_len/2.0 * G.Dxc<3>() :
                                                    P_all(ip, comp_k, j_coarse, i) + gx3p_coarse * 3*fine_cell_len/2.0 * G.Dxc<3>());

                                    // Prolongate ourselves
                                    Real gx3m, gx3p;
                                    Real gx3c =
                                        GradMinMod(P_all(ip, comp_k, j_cell, i), P_all(ip, wrap(comp_k - our_cell_len, interior_len, ng), j_cell, i),
                                                        P_all(ip,  wrap(comp_k + our_cell_len, interior_len, ng), j_cell, i),
                                                        our_cell_len * G.Dxc<3>(),
                                                        our_cell_len * G.Dxc<3>(), gx3m, gx3p);
                                    if constexpr (1) {
                                        gx3m = gx3c;
                                        gx3p = gx3c;
                                    }
                                    Real p_ours = ((comp_k - ng) % our_cell_len == 0) ?
                                                P_all(ip, comp_k, j_cell, i) - gx3m * fine_cell_len/2.0 * G.Dxc<3>() :
                                                P_all(ip, comp_k, j_cell, i) + gx3p * fine_cell_len/2.0 * G.Dxc<3>();

                                    // Leave the next row alone

                                    // But restrict the following row
                                    Real p_fine2 = 0.5 * (P_all(ip, comp_k, j_fine2, i) + P_all(ip, wrap(comp_k + fine2_cell_len, interior_len, ng), j_fine2, i));

                                    Real tmp;
                                    if (binner) {
                                        // Inner edge: outward is right
                                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                            0., p_coarse, p_ours, P_all(ip, comp_k, j_fine, i), 0., tmp, Pl_all(ip, comp_k, j, i));
                                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                            0., p_ours, P_all(ip, comp_k, j_fine, i), p_fine2, 0., Pr_all(ip, comp_k, j, i), tmp);
                                    } else {
                                        // Outer edge: outward is left
                                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                            0., p_fine2, P_all(ip, comp_k, j_fine, i), p_ours, 0., tmp, Pl_all(ip, comp_k, j, i));
                                        KReconstruction::reconstruct<KReconstruction::Type::linear_mc>(
                                            0., P_all(ip, comp_k, j_fine, i), p_ours, p_coarse, 0., Pr_all(ip, comp_k, j, i), tmp);
                                    }
                                }
                            }

                            // FLUX SMALL
                            {
                                // -> calculate the inward fluxes
                                for (int comp_k = k; comp_k < k + our_cell_len; comp_k += m::max(fine_cell_len, 1)) {
                                    // Left
                                    GRMHD::calc_4vecs(G, Pl_all, m_p, comp_k, j, i, loc, Dtmp);
                                    Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, gam, comp_k, j, i, 0, Ul_all, m_u, loc);
                                    Flux::prim_to_flux(G, Pl_all, m_p, Dtmp, emhd_params, gam, comp_k, j, i, dir, Fl_all, m_u, loc);
                                    // Magnetosonic speeds
                                    Real cmaxL, cminL;
                                    Flux::vchar_global(G, Pl_all, m_p, Dtmp, gam, emhd_params, comp_k, j, i, loc, dir, cmaxL, cminL);
                                    // Record speeds
                                    cmax(dir-1, comp_k, j, i) = m::max(0., cmaxL);
                                    cmin(dir-1, comp_k, j, i) = m::min(0., cminL);

                                    // Right
                                    GRMHD::calc_4vecs(G, Pr_all, m_p, comp_k, j, i, loc, Dtmp);
                                    Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, gam, comp_k, j, i, 0, Ur_all, m_u, loc);
                                    Flux::prim_to_flux(G, Pr_all, m_p, Dtmp, emhd_params, gam, comp_k, j, i, dir, Fr_all, m_u, loc);
                                    // Magnetosonic speeds
                                    Real cmaxR, cminR;
                                    Flux::vchar_global(G, Pr_all, m_p, Dtmp, gam, emhd_params, comp_k, j, i, loc, dir, cmaxR, cminR);

                                    // Reset cmax/cmin based on our flux
                                    cmax(dir-1, comp_k, j, i) =  m::max(cmax(dir-1, comp_k, j, i), cmaxR);
                                    cmin(dir-1, comp_k, j, i) = -m::min(cmin(dir-1, comp_k, j, i), cminR);

                                    // Use LLF flux
                                    PLOOP {
                                        if ((comp_k - ng) % our_cell_len == 0) {
                                            left_small_flux[ip] = Flux::llf(Fl_all(ip, comp_k, j, i), Fr_all(ip, comp_k, j, i),
                                                                        cmax(dir-1, comp_k, j, i), cmin(dir-1, comp_k, j, i),
                                                                        Ul_all(ip, comp_k, j, i), Ur_all(ip, comp_k, j, i));
                                        } else {
                                            right_small_flux[ip] = Flux::llf(Fl_all(ip, comp_k, j, i), Fr_all(ip, comp_k, j, i),
                                                                        cmax(dir-1, comp_k, j, i), cmin(dir-1, comp_k, j, i),
                                                                        Ul_all(ip, comp_k, j, i), Ur_all(ip, comp_k, j, i));
                                        }
                                    }
                                }
                            }

                            // Final flux set
                            if (j == j_f) {
                                PLOOP {
                                    // No flux through the polar face itself
                                    for (int comp_k = k; comp_k < k + our_cell_len; comp_k++) {
                                        F.flux(X2DIR, ip, comp_k, j, i) = 0.0;
                                    }
                                    // Split the single *theta* flux equally among *phi* fluxes at the fine level,
                                    // since the theta-direction "face" at the pole has no size
                                    // TODO this is very dangerous, it should be reintroduced but like, safely
                                    // if (binner) {
                                    //     F.flux(X3DIR, ip, k, j, i) += 0.5 * large_flux[ip];
                                    //     F.flux(X3DIR, ip, k + our_cell_len, j, i) -= 0.5 * large_flux[ip];
                                    // } else {
                                    //     F.flux(X3DIR, ip, k, j - 1, i) -= 0.5 * large_flux[ip];
                                    //     F.flux(X3DIR, ip, k + our_cell_len, j - 1, i) += 0.5 * large_flux[ip];
                                    // }
                                }
                            } else {
                                PLOOP {
                                    // Flux-correct and split the single resultant flux equally down to the fine zones
                                    for (int comp_k = k; comp_k < k + our_cell_len; comp_k++) {
                                        F.flux(X2DIR, ip, comp_k, j, i) = 0.5*(large_flux[ip] + 0.5*right_small_flux[ip] + 0.5*left_small_flux[ip]);
                                    }
                                }
                            }

                        }
                    }
                );

                // Cells corresponding to our range of faces end one index earlier!
                pmb->par_for("ISMR_fluxes_13", 0, nvar-1, bCC.ks, bCC.ke, j_p.s, j_p.e - 1, bCC.is, bCC.ie,
                    KOKKOS_LAMBDA (const int &v, const int &k, const int &j, const int &i) {
                        // Inner cells must match their *outside* fluxes
                        const int our_cell_len = m::min((int) m::pow(2, ((binner) ? jps - (j + 1) : j - jps) + 1), interior_len);

                        // we always run over the interior only, so this is valid
                        // TODO reorganize for less for loops
                        if ((k-ng) % our_cell_len == 0) {

                            // Set the internal *phi* faces by interpolation from the ends
                            // Very similar to setting internal B via the divergence-zero constraint
                            for (int comp_k = k+1; comp_k < k + our_cell_len; comp_k++) {
                                F.flux(X3DIR, v, comp_k, j, i) = ((comp_k - k) * F.flux(X3DIR, v, k + our_cell_len, j, i) +
                                                                (k + our_cell_len - comp_k) * F.flux(X3DIR, v, k, j, i)) / our_cell_len;
                            }

                            // Set all *r* faces to the average of computed fluxes.  Radial fluxes *should* match pretty closely anyway,
                            // since there is no refinement nor bonding in this direction.
                            // TODO could probably get away with setting first flux...
                            Real per_cell_flux = 0.;
                            for (int comp_k = k; comp_k < k + our_cell_len; comp_k++)
                                per_cell_flux += F.flux(X1DIR, v, comp_k, j, i);
                            per_cell_flux /= our_cell_len;
                            for (int comp_k = k; comp_k < k + our_cell_len; comp_k++)
                                F.flux(X1DIR, v, comp_k, j, i) = per_cell_flux;

                        }
                    }
                );

            }
        }
    }

    EndFlag();
    return TaskStatus::complete;
}
