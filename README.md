# GSD Kelompok 3 — revisi manual fitur identik

## Kandidat utama yang disepakati
- 8 fitur seleksi MI + pruning Spearman dari train: xwoba, xslg, xba, k_pct, put_away_pct, barrel_pct, hard_hit_pct, log_pitches (urutan mengikuti ranking aktual). GAT, graf dan RF wajib identik.
- Weighted Euclidean dengan bobot MI training (rata-rata 1), Union k-NN k=5. Mahalanobis regularisasi, Manhattan, cosine dan Euclidean biasa sebagai alternatif.
- GAT dari nol, Linear/BN/ReLU, 4 head × 8, ELU, residual hidden dan proyeksi residual output 32→3; dropout fitur 0.2, attention 0.05, Adam lr 0.005, weight decay 0.0005.
- RF menggunakan fitur sama dan parameter final tetap: 250 pohon, max_depth 8, min_samples_leaf 4, max_features sqrt. Tabel tuning tetap direproduksi sebagai pembanding. Evaluasi dua ensemble tiga seed identik; hasil tiap seed juga tersedia. Kandidat utama dikunci dari eksplorasi terdahulu; hasil screening baru tidak dipilih dari test.
- `eksperimen_terdahulu/` menyimpan CSV eksplorasi sebelumnya sebagai dasar keputusan; **bukan output run terbaru**. Rata-rata validasi lama GAT 69,77%, RF 69,46%, tetapi RF unggul pada split alternatif. Hasil run baru dapat berbeda karena implementasi, seed, hyperparameter dan versi library. Baca `output/results/validasi_final_per_seed.csv`, `hasil_akhir.csv`, `ablation_residual_jarak.csv` dan `ringkasan_hasil.txt`.

## Batasan
Statistik performa di musim sama merupakan proksi agregat outcome, bukan prediksi masa depan. RV100 dan komponennya tidak menjadi input. MI memakai label train sehingga jarak berbobot bukan unsupervised. Graf transduktif memakai fitur semua node; tidak memakai label val/test saat training. Test lama sudah pernah diperiksa; hasil hanya eksploratif. RF vs GAT tidak mengisolasi kontribusi graf secara kausal. Tidak ada skenario GAT self-loop-only, tetapi self-loop internal GAT tetap. Proposal PDF perlu disesuaikan dengan fitur/arsitektur baru. Tidak ada jaminan GAT unggul.

## Verifikasi run 
Keempat notebook dijalankan berurutan dari folder bersih. Sembilan uji wajib GAT lulus. Macro F1 validasi rata-rata tiga seed: GAT 69,84%, RF 69,46%. Testing lama (ensemble): GAT accuracy 68,85%, Macro F1 67,95%; RF accuracy 68,03%, Macro F1 67,45%. CI bootstrap selisih Macro F1 mencakup nol, sehingga belum ada bukti keunggulan konsisten. Bobot MI dan residual output diuji ulang; manfaat marginal residual pada graf berbobot sangat kecil dalam run ini. Hasil aktual di `output/results/`.
