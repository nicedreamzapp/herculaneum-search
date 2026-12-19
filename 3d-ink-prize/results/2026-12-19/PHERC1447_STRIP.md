# First judged-scan run: PHerc1447 w058 strip, legal region only (2026-12-19)

PHerc1447 is one of the 13 judged scans (8.64 µm, uint8). We ran the frozen pipeline on 35 crops (z 13184 to 14208,
all below the reserved start at z 16198) covering columns 500 to 1500 of incrop's PHerc1447 benchmark strip
(w058, rows 3040 to 3645). The ink was gathered at the w058 mesh points with the band max over -4..+4 voxels along
the recto normal (incrop's gather and blending) and scored against the human label at 1 voxel per pixel. The mesh
and labels were used only to score. Zoom 1.0937 (8.64 / 7.9, the rule under test that night; the shipped rule now
gives 1.0885).

| Method | AUC | Scored on |
|---|---|---|
| ours, argus-v3 reader (submitted default) | 0.827 | 150,686 pixels, columns 500-1500 of the strip, 99.5% covered |
| ours, reader-v3 reader | 0.840 | the same pixels |
| incrop (published, mesh-free) | 0.811 | incrop's whole PHerc1447 strip |
| recto-stos (published) | 0.745 | its published PHerc1447 figure |

The incrop and recto-stos rows are their published numbers on the whole strip, not a rerun on our 1000 columns, so
the comparison is indicative only. Ink fraction in the scored pixels: 40.5%. No pixel had a wrong-sign normal.

Picture: [strip_w058_c500_1500_argus_vs_rv3_vs_label.png](strip_w058_c500_1500_argus_vs_rv3_vs_label.png)
(argus-v3, reader-v3, human label). Ink shows as blobs at roughly letter spacing; letters are not readable.
