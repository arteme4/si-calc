/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(sw/zbl,PairSWZBL);
// clang-format on
#else

#ifndef LMP_PAIR_SW_ZBL_H
#define LMP_PAIR_SW_ZBL_H

#include "pair_sw.h"

namespace LAMMPS_NS {

class PairSWZBL : public PairSW {
 public:
  PairSWZBL(class LAMMPS *);
  
  static constexpr int NPARAMS_PER_LINE = 18;

 protected:
  double global_a_0;
  double global_epsilon_0;
  double global_e;

  void read_file(char *) override;
  void twobody(Param *, double, double &, int, double &) override;
  
  double F_fermi(double r, Param *param);
  double F_fermi_d(double r, Param *param);
  double zbl_energy(double r, Param *param);
  double zbl_force(double r, Param *param);
};

}    // namespace LAMMPS_NS

#endif
#endif