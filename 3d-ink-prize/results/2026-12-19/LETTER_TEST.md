# Letter test: four readers on five human-labelled sheets (2026-12-19)

Threshold per reader fixed on 0139_w035 (max centreline F1), applied unchanged to the other sheets. Means are over the 4 held-out sheets (w039, w040, w041, 0841_213127; w035 excluded because the threshold was picked there).

| Reader | thr | mean AUC | mean centreline F1 | mean clDice | mean worst-quartile letter F1 | mean area/label |
|---|---|---|---|---|---|---|
| argus-v3 | 0.45 | 0.916 | 0.138 | 0.846 | 0.091 | 1.04 |
| reader-v3 | 0.45 | 0.925 | 0.192 | 0.869 | 0.133 | 0.84 |
| thin4000 | 0.2 | 0.869 | 0.149 | 0.823 | 0.106 | 0.91 |
| thinlast | 0.25 | 0.883 | 0.146 | 0.827 | 0.087 | 0.87 |

| Reader | Sheet | AUC | cl F1 | prec | rec | clDice | letters | worst-q letter F1 | area/label |
|---|---|---|---|---|---|---|---|---|---|
| argus-v3 | 0139_w035 | 0.952 | 0.210 | 0.218 | 0.202 | 0.885 | 11 | 0.143 | 0.93 |
| argus-v3 | 0139_w039 | 0.932 | 0.156 | 0.154 | 0.157 | 0.884 | 6 | 0.095 | 1.04 |
| argus-v3 | 0139_w040 | 0.892 | 0.169 | 0.173 | 0.165 | 0.841 | 17 | 0.078 | 0.93 |
| argus-v3 | 0139_w041 | 0.925 | 0.111 | 0.095 | 0.135 | 0.868 | 4 | 0.107 | 1.07 |
| argus-v3 | 0841_213127 | 0.917 | 0.118 | 0.103 | 0.137 | 0.792 | 6 | 0.083 | 1.11 |
| reader-v3 | 0139_w035 | 0.959 | 0.268 | 0.301 | 0.241 | 0.895 | 11 | 0.185 | 0.85 |
| reader-v3 | 0139_w039 | 0.963 | 0.273 | 0.277 | 0.270 | 0.914 | 6 | 0.224 | 0.88 |
| reader-v3 | 0139_w040 | 0.898 | 0.192 | 0.206 | 0.179 | 0.833 | 17 | 0.101 | 0.81 |
| reader-v3 | 0139_w041 | 0.931 | 0.146 | 0.136 | 0.158 | 0.913 | 4 | 0.11 | 0.88 |
| reader-v3 | 0841_213127 | 0.906 | 0.156 | 0.151 | 0.162 | 0.815 | 6 | 0.098 | 0.79 |
| thin4000 | 0139_w035 | 0.920 | 0.242 | 0.256 | 0.229 | 0.873 | 11 | 0.122 | 0.83 |
| thin4000 | 0139_w039 | 0.893 | 0.170 | 0.171 | 0.169 | 0.879 | 6 | 0.135 | 0.88 |
| thin4000 | 0139_w040 | 0.862 | 0.179 | 0.190 | 0.170 | 0.828 | 17 | 0.086 | 0.82 |
| thin4000 | 0139_w041 | 0.881 | 0.112 | 0.099 | 0.129 | 0.827 | 4 | 0.088 | 0.90 |
| thin4000 | 0841_213127 | 0.839 | 0.137 | 0.117 | 0.164 | 0.758 | 6 | 0.115 | 1.03 |
| thinlast | 0139_w035 | 0.933 | 0.245 | 0.267 | 0.225 | 0.881 | 11 | 0.089 | 0.80 |
| thinlast | 0139_w039 | 0.907 | 0.177 | 0.183 | 0.172 | 0.868 | 6 | 0.107 | 0.83 |
| thinlast | 0139_w040 | 0.869 | 0.174 | 0.190 | 0.160 | 0.827 | 17 | 0.081 | 0.80 |
| thinlast | 0139_w041 | 0.896 | 0.099 | 0.093 | 0.106 | 0.840 | 4 | 0.095 | 0.88 |
| thinlast | 0841_213127 | 0.858 | 0.133 | 0.121 | 0.147 | 0.773 | 6 | 0.064 | 0.95 |

Sheets: PHerc0139 w035, w039, w040, w041 and PHerc0841 seg 20260220213127, all with human ink labels. Readers:
argus-v3 (the submitted default), reader-v3, and two snapshots of our thin-target retrain (step 4000 and the last
save before it was stopped at step 4950). "cl F1" is centreline F1 (prediction and label skeletons matched), clDice
is the skeleton overlap score, worst-quartile letter F1 is the mean F1 of the worst 25% of letters on a sheet.

Reading: reader-v3 is best on every letter metric on the held-out sheets; the thin retrain gives a small centreline
gain over argus-v3 but is worse than reader-v3 and loses AUC, so it was dropped. No reader gives nameable letters yet.
