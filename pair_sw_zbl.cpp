// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   This file implements a SW/ZBL variant:
   - 3-body term is the original Stillinger-Weber (handled by PairSW)
   - 2-body term is smoothly switched between ZBL (short range) and SW (normal range)
     using a Fermi-like function (analogous in spirit to tersoff/zbl).

   Contributing author: [Ваше имя]
------------------------------------------------------------------------- */

#include "pair_sw_zbl.h"

#include "comm.h"
#include "error.h"
#include "math_const.h"
#include "math_special.h"
#include "memory.h"
#include "potential_file_reader.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace MathConst;
using namespace MathSpecial;

static constexpr int DELTA = 4;

/* ---------------------------------------------------------------------- */

PairSWZBL::PairSWZBL(LAMMPS *lmp) : PairSW(lmp)
{
  // hard-wired constants in metal or real units
  // a0 = Bohr radius
  // epsilon0 = permittivity of vacuum = q / energy-distance units
  // e = unit charge
  // 1 Kcal/mole = 0.043365121 eV

  if (strcmp(update->unit_style,"metal") == 0) {
    global_a_0 = 0.529;
    global_epsilon_0 = 0.00552635;
    global_e = 1.0;
  } else if (strcmp(update->unit_style,"real") == 0) {
    global_a_0 = 0.529;
    global_epsilon_0 = 0.00552635 * 0.043365121;
    global_e = 1.0;
  } else error->all(FLERR,"Pair sw/zbl requires metal or real units");
}

/* ---------------------------------------------------------------------- */

void PairSWZBL::read_file(char *file)
{
  memory->sfree(params);
  params = nullptr;
  nparams = maxparam = 0;

  if (comm->me == 0) {
    PotentialFileReader reader(lmp, file, "sw/zbl", unit_convert_flag);
    char *line;

    int unit_convert = reader.get_unit_convert();
    double conversion_factor =
      utils::get_conversion_factor(utils::ENERGY, unit_convert);

    while ((line = reader.next_line(NPARAMS_PER_LINE))) {
      try {
        ValueTokenizer values(line);

        std::string iname = values.next_string();
        std::string jname = values.next_string();
        std::string kname = values.next_string();

        int ielement, jelement, kelement;

        for (ielement = 0; ielement < nelements; ielement++)
          if (iname == elements[ielement]) break;
        if (ielement == nelements) continue;

        for (jelement = 0; jelement < nelements; jelement++)
          if (jname == elements[jelement]) break;
        if (jelement == nelements) continue;

        for (kelement = 0; kelement < nelements; kelement++)
          if (kname == elements[kelement]) break;
        if (kelement == nelements) continue;

        if (nparams == maxparam) {
          maxparam += DELTA;
          params = (Param *) memory->srealloc(params, maxparam*sizeof(Param),
                                              "pair:params");
          memset(params + nparams, 0, DELTA*sizeof(Param));
        }

        params[nparams].ielement = ielement;
        params[nparams].jelement = jelement;
        params[nparams].kelement = kelement;

        // SW стандартные поля (как в pair_sw.cpp / исходном sw параметр-файле)
        params[nparams].epsilon  = values.next_double();
        params[nparams].sigma    = values.next_double();
        params[nparams].littlea  = values.next_double();
        params[nparams].lambda   = values.next_double();
        params[nparams].gamma    = values.next_double();
        params[nparams].costheta = values.next_double();
        params[nparams].biga     = values.next_double();
        params[nparams].bigb     = values.next_double();
        params[nparams].powerp   = values.next_double();
        params[nparams].powerq   = values.next_double();
        params[nparams].tol      = values.next_double();

        // ZBL доп. поля
        params[nparams].Z_i      = values.next_double();
        params[nparams].Z_j      = values.next_double();
        params[nparams].ZBLcut   = values.next_double();
        params[nparams].ZBLexpscale = values.next_double();

        if (unit_convert) params[nparams].epsilon *= conversion_factor;
        if (skip_threebody_flag) params[nparams].lambda = 0.0;

      } catch (TokenizerException &e) {
        error->one(FLERR, e.what());
      }

      // проверки (минимальные, по аналогии твоим версиям)
      if (params[nparams].epsilon < 0.0 ||
          params[nparams].sigma < 0.0 ||
          params[nparams].littlea < 0.0 ||
          params[nparams].lambda < 0.0 ||
          params[nparams].gamma < 0.0 ||
          params[nparams].biga < 0.0 ||
          params[nparams].bigb < 0.0 ||
          params[nparams].powerp < 0.0 ||
          params[nparams].powerq < 0.0 ||
          params[nparams].tol < 0.0 ||
          params[nparams].Z_i < 1.0 ||
          params[nparams].Z_j < 1.0 ||
          params[nparams].ZBLcut < 0.0 ||
          params[nparams].ZBLexpscale < 0.0)
        error->one(FLERR,"Illegal Stillinger-Weber/ZBL parameter");

      nparams++;
    }
  }

  MPI_Bcast(&nparams, 1, MPI_INT, 0, world);
  MPI_Bcast(&maxparam, 1, MPI_INT, 0, world);

  if (comm->me != 0) {
    params = (Param *) memory->srealloc(params, maxparam*sizeof(Param),
                                        "pair:params");
  }

  MPI_Bcast(params, maxparam*sizeof(Param), MPI_BYTE, 0, world);
}

/* ----------------------------------------------------------------------
   Fermi-like smoothing function
------------------------------------------------------------------------- */

double PairSWZBL::F_fermi(double r, Param *param)
{
  return 1.0 / (1.0 + exp(-param->ZBLexpscale * (r - param->ZBLcut)));
}

/* ---------------------------------------------------------------------- */

double PairSWZBL::F_fermi_d(double r, Param *param)
{
  double exp_term = exp(-param->ZBLexpscale * (r - param->ZBLcut));
  return param->ZBLexpscale * exp_term /
         square(1.0 + exp_term);
}

/* ----------------------------------------------------------------------
   ZBL energy (scalar)
------------------------------------------------------------------------- */

double PairSWZBL::zbl_energy(double r, Param *param)
{
  const double esq = square(global_e);
  const double a_ij = (0.8854 * global_a_0) /
    (pow(param->Z_i, 0.23) + pow(param->Z_j, 0.23));
  const double premult = (param->Z_i * param->Z_j * esq) /
    (4.0 * MY_PI * global_epsilon_0);

  const double x = r / a_ij;
  const double phi =
      0.1818 * exp(-3.2    * x) +
      0.5099 * exp(-0.9423 * x) +
      0.2802 * exp(-0.4029 * x) +
      0.02817* exp(-0.2016 * x);

  return premult * (phi / r);
}

/* ----------------------------------------------------------------------
   ZBL force magnitude (NOT fpair), i.e. force = -dE/dr
------------------------------------------------------------------------- */

double PairSWZBL::zbl_force(double r, Param *param)
{
  const double esq = square(global_e);
  const double a_ij = (0.8854 * global_a_0) /
    (pow(param->Z_i, 0.23) + pow(param->Z_j, 0.23));
  const double premult = (param->Z_i * param->Z_j * esq) /
    (4.0 * MY_PI * global_epsilon_0);

  const double x = r / a_ij;
  const double phi =
      0.1818 * exp(-3.2    * x) +
      0.5099 * exp(-0.9423 * x) +
      0.2802 * exp(-0.4029 * x) +
      0.02817* exp(-0.2016 * x);

  const double dphi_dr =
    (1.0 / a_ij) * (
      -3.2    * 0.1818 * exp(-3.2    * x) -
      0.9423  * 0.5099 * exp(-0.9423 * x) -
      0.4029  * 0.2802 * exp(-0.4029 * x) -
      0.2016  * 0.02817* exp(-0.2016 * x)
    );

  // E = premult*phi/r
  // dE/dr = premult*(dphi/dr * 1/r - phi/r^2)
  // force = -dE/dr
  const double dEdr = premult * (dphi_dr / r - phi / (r*r));
  return -dEdr;
}

/* ----------------------------------------------------------------------
   2-body: smooth mix ZBL <-> SW using E and dE/dr (tersoff/zbl-like)
------------------------------------------------------------------------- */

void PairSWZBL::twobody(Param *param, double rsq, double &fforce,
                        int eflag, double &eng)
{
  const double r = sqrt(rsq);
  if (r <= 0.0) { fforce = 0.0; if (eflag) eng = 0.0; return; }

  // SW part from parent (energy + fpair)
  double fpair_sw = 0.0;
  double E_sw = 0.0;
  PairSW::twobody(param, rsq, fpair_sw, 1, E_sw);

  // convert SW fpair to force magnitude and dE/dr
  // force_sw = fpair_sw * r ; dEdr_sw = -force_sw
  const double force_sw = fpair_sw * r;
  const double dEdr_sw = -force_sw;

  // ZBL
  const double E_zbl = zbl_energy(r, param);
  const double force_zbl = zbl_force(r, param);
  const double dEdr_zbl = -force_zbl;

  // Fermi switch
  const double F  = F_fermi(r, param);
  const double Fd = F_fermi_d(r, param);

  // mixed energy
  const double E_mix = (1.0 - F) * E_zbl + F * E_sw;

  // d/dr[(1-F)Ez + F Esw] = (1-F)Ez' + F Esw' + F'(Esw - Ez)
  const double dEdr_mix =
      (1.0 - F) * dEdr_zbl +
       F        * dEdr_sw +
       Fd       * (E_sw - E_zbl);

  // output
  if (eflag) eng = E_mix;

  // fforce is fpair = force/r, force = -dE/dr
  const double force_mix = -dEdr_mix;
  fforce = force_mix / r;
}
