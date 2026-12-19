#!/bin/zsh
cd ~/vesuvius-3d-ink
T=data/sharp/tools/shift_vs_volume.py
for a in "PHerc0139 20250831000000-w040_2025083102 human" "PHerc0139 20250831000000-w040_2025083102 map24" \
         "PHerc0139 20260108000000-w041_2026010816 human" "PHerc0139 20260108000000-w041_2026010816 map24" \
         "PHerc0139 20260126000000-w045_2026012619 target" "PHerc0139 20260130000000-w031_2026013019 target" "PHerc0139 20250108000001-w026_2025010854 target" \
         "PHerc0814 20250925182632-auto_grown_20250925182632715 target" "PHerc0814 20250925204843-auto_grown_20250925204843950 target" "PHerc0814 20250925161630-auto_grown_20250925161630635 target" \
         "PHerc0500P2 20250611133823-z_dbg_gen_00130_inp_hr target" "PHerc0500P2 20250609204953-z_dbg_gen_00612 target" "PHerc0500P2 20250628074500-500P2_front target"; do
  nice -n 10 .venv/bin/python $T ${=a} int,argus 4 1024 2>&1 | grep MEAN
done
echo BATCHDONE
