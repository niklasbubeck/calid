/** Table data transcribed from the CaLID paper (IEEE TMI). */

export const table1Data = [
  { dim: "2D", model: "Bilinear Pixel", psnr: "19.795±1.55", ssim: "0.535±0.05", lpips: "0.149±0.02", rfid: "84.050", gen: "—" },
  { dim: "2D", model: "Bilinear Latent", psnr: "20.397±1.64", ssim: "0.586±0.05", lpips: "0.172±0.03", rfid: "92.685", gen: "—" },
  { dim: "2D", model: "DiffAE [18]", psnr: "20.741±1.44", ssim: "0.597±0.06", lpips: "0.127±0.02", rfid: "88.111", gen: "7.875s" },
  { dim: "2D", model: "DMCVR [21]", psnr: "21.023±1.72", ssim: "0.631±0.05", lpips: "0.124±0.03", rfid: "87.995", gen: "8.966s" },
  { dim: "2D", model: "CaLID", psnr: "22.748±2.14", ssim: "0.755±0.07", lpips: "0.097±0.02", rfid: "55.585", gen: "3.025s", calid: true },
  { dim: "2D", model: "CaLID+", psnr: "24.160±2.35", ssim: "0.778±0.07", lpips: "0.086±0.02", rfid: "31.508", gen: "8.942s", calid: true },
  { dim: "2D+T", model: "CaLID", psnr: "22.246±1.91", ssim: "0.706±0.07", lpips: "0.125±0.02", rfid: "55.489", gen: "13.480s", calid: true },
  { dim: "2D+T", model: "CaLID+", psnr: "23.557±2.11", ssim: "0.757±0.06", lpips: "0.116±0.02", rfid: "53.928", gen: "39.823s", calid: true },
];

/** Table II — all regions in one block (MedFormer segmentation). */
export const table2Data = [
  { region: "Regional mean", model: "DiffAE [18]", dice: "0.82±0.08", asd: "1.15±0.97", hd: "3.67±1.61", assd: "1.15±0.92" },
  { region: "Regional mean", model: "DMCVR [21]", dice: "0.82±0.08", asd: "1.18±0.99", hd: "3.68±1.69", assd: "1.18±0.97" },
  { region: "Regional mean", model: "CaLID+", dice: "0.86±0.09", asd: "0.85±0.88", hd: "2.82±1.58", assd: "0.90±0.83", calid: true },
  { region: "Regional mean", model: "Original", dice: "0.96±0.12", asd: "0.33±0.43", hd: "1.84±3.00", assd: "0.35±0.60" },
  { region: "LVC", model: "DiffAE [18]", dice: "0.90±0.05", asd: "1.00±1.30", hd: "2.46±1.84", assd: "1.01±1.22" },
  { region: "LVC", model: "DMCVR [21]", dice: "0.90±0.05", asd: "1.00±1.29", hd: "2.51±1.84", assd: "1.02±1.26" },
  { region: "LVC", model: "CaLID+", dice: "0.92±0.06", asd: "0.82±1.23", hd: "2.05±1.81", assd: "0.83±1.16", calid: true },
  { region: "LVC", model: "Original", dice: "0.98±1.36", asd: "0.25±0.49", hd: "1.24±3.48", assd: "0.26±0.73" },
  { region: "LVM", model: "DiffAE [18]", dice: "0.75±0.15", asd: "0.87±1.11", hd: "3.11±1.82", assd: "0.89±1.05" },
  { region: "LVM", model: "DMCVR [21]", dice: "0.75±0.15", asd: "0.86±1.47", hd: "3.09±2.13", assd: "0.89±1.46" },
  { region: "LVM", model: "CaLID+", dice: "0.80±0.16", asd: "0.72±1.06", hd: "2.51±1.78", assd: "0.76±1.00", calid: true },
  { region: "LVM", model: "Original", dice: "0.95±0.12", asd: "0.26±1.35", hd: "1.44±4.11", assd: "0.27±1.45" },
  { region: "RVC", model: "DiffAE [18]", dice: "0.82±0.06", asd: "1.58±0.70", hd: "5.45±1.95", assd: "1.57±0.64" },
  { region: "RVC", model: "DMCVR [21]", dice: "0.82±0.05", asd: "1.68±0.58", hd: "5.46±1.84", assd: "1.63±0.52" },
  { region: "RVC", model: "CaLID+", dice: "0.87±0.06", asd: "1.01±0.58", hd: "3.89±2.16", assd: "1.10±0.54", calid: true },
  { region: "RVC", model: "Original", dice: "0.94±0.17", asd: "0.48±0.81", hd: "2.82±5.83", assd: "0.52±1.17" },
];

export const table5Data = [
  { phenotype: "RVESV (mL)", diffae: "6.902±5.83", dmcvr: "7.045±5.67", calid2d: "6.532±5.49", orig2d: "6.552±5.57", calid2dt: "5.424±4.58", orig2dt: "5.177±4.33" },
  { phenotype: "LVESV (mL)", diffae: "5.821±4.89", dmcvr: "6.023±4.96", calid2d: "5.724±4.72", orig2d: "5.758±4.91", calid2dt: "4.774±3.97", orig2dt: "4.569±3.79" },
  { phenotype: "RVEDV (mL)", diffae: "9.651±7.96", dmcvr: "9.941±7.95", calid2d: "9.208±7.59", orig2d: "8.881±7.56", calid2dt: "7.679±3.97", orig2dt: "7.572±6.38" },
  { phenotype: "LVEDV (mL)", diffae: "7.105±6.13", dmcvr: "7.025±6.05", calid2d: "6.645±5.82", orig2d: "6.988±6.07", calid2dt: "7.375±5.89", orig2dt: "7.837±6.08" },
  { phenotype: "RVEF (%)", diffae: "—", dmcvr: "—", calid2d: "—", orig2d: "—", calid2dt: "3.331±2.69", orig2dt: "3.266±2.55" },
  { phenotype: "LVEF (%)", diffae: "—", dmcvr: "—", calid2d: "—", orig2d: "—", calid2dt: "3.062±2.42", orig2dt: "2.996±2.36" },
];
