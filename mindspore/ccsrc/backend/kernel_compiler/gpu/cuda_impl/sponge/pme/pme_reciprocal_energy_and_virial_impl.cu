/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "backend/kernel_compiler/gpu/cuda_impl/sponge/pme/pme_reciprocal_energy_and_virial_impl.cuh"
#include "backend/kernel_compiler/gpu/cuda_impl/sponge/pme/pme_common.cuh"

void PMEReciprocalEnergyAndVirial(int fftx, int ffty, int fftz, int atom_numbers, float beta, float *PME_BC,
                                  int *pme_uxyz, float *pme_frxyz, float *PME_Q, float *pme_fq, int *PME_atom_near,
                                  int *pme_kxyz, const unsigned int *uint_crd_f, const float *charge,
                                  int *nl_atom_numbers, int *nl_atom_serial, int *nl, const float *scaler_f,
                                  const int *excluded_list_start, const int *excluded_list,
                                  const int *excluded_atom_numbers, float *d_reciprocal_ene, float *d_self_ene,
                                  float *d_direct_ene, float *d_correction_ene, dim3 thread_PME, int PME_Nin,
                                  int PME_Nfft, int PME_Nall, const cufftHandle &PME_plan_r2c,
                                  const cufftHandle &PME_plan_c2r, float *PME_FBCFQ, float *neutralizing_factor,
                                  float *charge_sum, int max_neighbor_numbers, cudaStream_t stream) {
  // Reset_List<<<ceilf(static_cast<float>(3. * atom_numbers) / 128), 128, 0, stream>>>(3 * atom_numbers, force, 0.);
  UNSIGNED_INT_VECTOR *uint_crd =
    const_cast<UNSIGNED_INT_VECTOR *>(reinterpret_cast<const UNSIGNED_INT_VECTOR *>(uint_crd_f));
  UNSIGNED_INT_VECTOR *PME_uxyz = reinterpret_cast<UNSIGNED_INT_VECTOR *>(pme_uxyz);
  UNSIGNED_INT_VECTOR *PME_kxyz = reinterpret_cast<UNSIGNED_INT_VECTOR *>(pme_kxyz);
  Reset_List<<<3 * atom_numbers / 32 + 1, 32, 0, stream>>>(3 * atom_numbers, reinterpret_cast<int *>(PME_uxyz),
                                                           1 << 30);
  VECTOR *scaler = const_cast<VECTOR *>(reinterpret_cast<const VECTOR *>(scaler_f));
  NEIGHBOR_LIST *nl_a = reinterpret_cast<NEIGHBOR_LIST *>(nl);
  construct_neighbor_list_kernel<<<ceilf(static_cast<float>(atom_numbers) / 128), 128, 0, stream>>>(
    atom_numbers, max_neighbor_numbers, nl_atom_numbers, nl_atom_serial, nl_a);

  VECTOR *PME_frxyz = reinterpret_cast<VECTOR *>(pme_frxyz);
  // VECTOR *frc = reinterpret_cast<VECTOR *>(force);

  cufftComplex *PME_FQ = reinterpret_cast<cufftComplex *>(pme_fq);

  // initial end
  // Reset_List<<<ceilf(static_cast<float>(3. * atom_numbers) / 128), 128, 0, stream>>>(
  //   3 * atom_numbers, reinterpret_cast<float *>(frc), 0.);

  PME_Atom_Near<<<atom_numbers / 32 + 1, 32, 0, stream>>>(
    uint_crd, PME_atom_near, PME_Nin, periodic_factor_inverse * fftx, periodic_factor_inverse * ffty,
    periodic_factor_inverse * fftz, atom_numbers, fftx, ffty, fftz, PME_kxyz, PME_uxyz, PME_frxyz);

  Reset_List<<<PME_Nall / 1024 + 1, 1024, 0, stream>>>(PME_Nall, PME_Q, 0);
  Reset_List<<<PME_Nall / 1024 + 1, 1024, 0, stream>>>(PME_Nall, PME_FBCFQ, 0);

  PME_Q_Spread<<<atom_numbers / thread_PME.x + 1, thread_PME, 0, stream>>>(PME_atom_near, charge, PME_frxyz, PME_Q,
                                                                           PME_kxyz, atom_numbers);

  cufftExecR2C(PME_plan_r2c, reinterpret_cast<float *>(PME_Q), reinterpret_cast<cufftComplex *>(PME_FQ));
  PME_BCFQ<<<PME_Nfft / 1024 + 1, 1024, 0, stream>>>(PME_FQ, PME_BC, PME_Nfft);

  cufftExecC2R(PME_plan_c2r, reinterpret_cast<cufftComplex *>(PME_FQ), reinterpret_cast<float *>(PME_FBCFQ));

  // PME_Final<<<atom_numbers / thread_PME.x + 1, thread_PME, 0, stream>>>(PME_atom_near, charge, PME_Q, frc, PME_frxyz,
  //                                                                       PME_kxyz, PME_inverse_box_vector,
  //                                                                       atom_numbers);

  PME_Energy_Product<<<1, 1024>>>(PME_Nall, PME_Q, PME_FBCFQ, d_reciprocal_ene);
  Scale_List<<<1, 1, 0, stream>>>(1, d_reciprocal_ene, 0.5);

  PME_Energy_Product<<<1, 1024, 0, stream>>>(atom_numbers, charge, charge, d_self_ene);
  Scale_List<<<1, 1, 0, stream>>>(1, d_self_ene, -beta / sqrtf(PI));

  Sum_Of_List<<<1, 1024>>>(atom_numbers, charge, charge_sum);
  device_add<<<1, 1>>>(d_self_ene, neutralizing_factor, charge_sum);

  Reset_List<<<1, 1, 0, stream>>>(1, d_direct_ene, 0.0);

  PME_Direct_Energy<<<atom_numbers / thread_PME.x + 1, thread_PME, 0, stream>>>(
    atom_numbers, nl_a, uint_crd, scaler, charge, beta, cutoff * cutoff, d_direct_ene);

  Reset_List<<<1, 1, 0, stream>>>(1, d_correction_ene, 0.0);
  PME_Excluded_Energy_Correction<<<atom_numbers / 32 + 1, 32, 0, stream>>>(
    atom_numbers, uint_crd, scaler, charge, beta, sqrtf(PI), excluded_list_start, excluded_list, excluded_atom_numbers,
    d_correction_ene);

  return;
}
