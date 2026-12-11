"""model_gat.py — Graph Attention Network (GAT) yang dibangun dari nol dengan PyTorch.

Acuan:
  [1] Veličković et al. (2018). Graph Attention Networks. ICLR. https://arxiv.org/abs/1710.10903
  [2] Brody, Alon & Yahav (2022). How Attentive are Graph Attention Networks? ICLR. https://arxiv.org/abs/2105.14491
"Pers." pada komentar = nomor persamaan di [1] Bagian 2.1.

Konvensi edge_index: baris 0 = simpul asal (j), baris 1 = simpul tujuan (i).
Pesan mengalir dari j ke i, lalu simpul i menggabungkan pesan dari semua tetangganya.
"""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

KEMIRINGAN_LEAKY_RELU = 0.2   # [1] Pers. 3


# ============================================================ fungsi bantu

def atur_seed(seed):
    """Kunci semua sumber acak agar hasil bisa diulang."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def tambah_self_loop(edge_index, jumlah_simpul):
    """Tambahkan busur i -> i. Pada [1], lingkungan N(i) mencakup simpul i sendiri."""
    tanpa_loop = edge_index[:, edge_index[0] != edge_index[1]]
    semua_simpul = torch.arange(jumlah_simpul, device=edge_index.device)
    self_loop = torch.stack([semua_simpul, semua_simpul])
    return torch.cat([tanpa_loop, self_loop], dim=1)

def softmax_per_simpul(skor, simpul_tujuan, jumlah_simpul):
    """Softmax skor attention per simpul tujuan ([1] Pers. 2).

    skor          : [jumlah_busur, jumlah_head]
    simpul_tujuan : [jumlah_busur], indeks simpul i dari tiap busur
    Hasil: alpha dengan jumlah alpha milik satu simpul (per head) = 1.
    """
    jumlah_head = skor.size(1)
    indeks = simpul_tujuan.unsqueeze(1).expand(-1, jumlah_head)

    # 1) kurangi nilai maksimum per simpul supaya exp() tidak overflow (hasil softmax tidak berubah)
    maksimum = torch.full((jumlah_simpul, jumlah_head), float("-inf"), device=skor.device)
    maksimum = maksimum.scatter_reduce(0, indeks, skor.detach(), reduce="amax")
    eksponen = torch.exp(skor - maksimum[simpul_tujuan])

    # 2) bagi dengan total eksponen milik simpul tujuan yang sama
    total = torch.zeros(jumlah_simpul, jumlah_head, device=skor.device)
    total = total.index_add_(0, simpul_tujuan, eksponen)
    return eksponen / (total[simpul_tujuan] + 1e-16)

class LapisanGAT(nn.Module):
    """Satu lapisan graph attention multi-head.

    GAT   [1]: e_ij = LeakyReLU( a^T [W h_i || W h_j] )            Pers. 1 & 3
    GATv2 [2]: e_ij = a^T LeakyReLU( W h_i + W h_j )               [2] Pers. 7, W = [W'||W']
    alpha_ij = softmax_j(e_ij)                                      Pers. 2
    h_i'     = sum_j alpha_ij W h_j                                 Pers. 4
    gabung_head=True  -> head digabung (concat)                    Pers. 5, lapisan tersembunyi
    gabung_head=False -> head dirata-rata                          Pers. 6, lapisan keluaran

    Catatan efisiensi: a^T [W h_i || W h_j] = a_tujuan^T W h_i + a_asal^T W h_j.
    Kedua bagian dihitung sekali per simpul, lalu dijumlahkan per busur (tanpa matriks N x N).
    """

    def __init__(self, dim_masuk, dim_keluar, jumlah_head=1, gabung_head=True,
                 dropout_attention=0.6, gatv2=False):
        super().__init__()
        self.dim_masuk, self.dim_keluar, self.jumlah_head = dim_masuk, dim_keluar, jumlah_head
        self.gabung_head, self.dropout_attention, self.gatv2 = gabung_head, dropout_attention, gatv2

        self.W = nn.Parameter(torch.empty(dim_masuk, jumlah_head * dim_keluar))
        if gatv2:
            self.a = nn.Parameter(torch.empty(1, jumlah_head, dim_keluar))
        else:
            self.a_asal = nn.Parameter(torch.empty(1, jumlah_head, dim_keluar))     # pasangan W h_j
            self.a_tujuan = nn.Parameter(torch.empty(1, jumlah_head, dim_keluar))   # pasangan W h_i
        dim_akhir = jumlah_head * dim_keluar if gabung_head else dim_keluar
        self.bias = nn.Parameter(torch.zeros(dim_akhir))

        # [1] Bagian 3.3: inisialisasi Glorot
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, x, edge_index, kembalikan_attention=False):
        jumlah_simpul = x.size(0)
        edge_index = tambah_self_loop(edge_index, jumlah_simpul)
        asal, tujuan = edge_index[0], edge_index[1]

        # Pers. 1: transformasi linear yang sama untuk semua simpul -> [N, head, dim_keluar]
        Wh = (x @ self.W).view(jumlah_simpul, self.jumlah_head, self.dim_keluar)

        # Pers. 3: skor attention untuk setiap busur -> [jumlah_busur, head]
        if self.gatv2:
            skor = (F.leaky_relu(Wh[tujuan] + Wh[asal], KEMIRINGAN_LEAKY_RELU) * self.a).sum(dim=-1)
        else:
            skor_asal = (Wh * self.a_asal).sum(dim=-1)
            skor_tujuan = (Wh * self.a_tujuan).sum(dim=-1)
            skor = F.leaky_relu(skor_tujuan[tujuan] + skor_asal[asal], KEMIRINGAN_LEAKY_RELU)

        # Pers. 2: normalisasi per simpul, lalu dropout pada alpha ([1] Bagian 3.3)
        alpha = softmax_per_simpul(skor, tujuan, jumlah_simpul)
        alpha_dropout = F.dropout(alpha, p=self.dropout_attention, training=self.training)

        # Pers. 4: jumlahkan pesan alpha_ij * W h_j ke simpul tujuan i
        pesan = alpha_dropout.unsqueeze(-1) * Wh[asal]
        h_baru = torch.zeros(jumlah_simpul, self.jumlah_head, self.dim_keluar, device=x.device)
        h_baru = h_baru.index_add_(0, tujuan, pesan)

        # Pers. 5 / 6: gabung atau rata-ratakan head
        if self.gabung_head:
            h_baru = h_baru.reshape(jumlah_simpul, self.jumlah_head * self.dim_keluar)
        else:
            h_baru = h_baru.mean(dim=1)
        h_baru = h_baru + self.bias

        if kembalikan_attention:
            return h_baru, (edge_index, alpha)
        return h_baru

class ModelGAT(nn.Module):
    """GAT dua lapisan sesuai proposal, dengan proyeksi dan residual.
    Input -> Linear -> BN -> ReLU -> Dropout -> GAT1 -> ELU -> Dropout
    -> penjumlahan residual -> GAT2 + proyeksi output h0 -> logits. Softmax hanya saat inferensi.
    Self-loop internal merupakan bagian GAT biasa, bukan eksperimen pembanding.
    """
    def __init__(self, jumlah_fitur, jumlah_kelas=3, dim_hidden=8, jumlah_head=4,
                 head_keluaran=1, dropout=0.3, dropout_input=None,
                 dropout_attention=None, gatv2=False, residual_output=True):
        super().__init__()
        if gatv2 or head_keluaran != 1:
            raise ValueError("Rancangan ini menggunakan GAT asli dan satu output head.")
        D = dim_hidden * jumlah_head
        self.dropout = dropout
        self.dropout_input = dropout if dropout_input is None else dropout_input
        p_attention = dropout if dropout_attention is None else dropout_attention
        self.proyeksi = nn.Linear(jumlah_fitur, D)
        self.normalisasi = nn.BatchNorm1d(D)
        self.lapisan1 = LapisanGAT(D, dim_hidden, jumlah_head, True, p_attention)
        self.lapisan2 = LapisanGAT(D, jumlah_kelas, 1, False, p_attention)
        self.residual_output = residual_output
        self.skip_output = nn.Linear(D, jumlah_kelas) if residual_output else None
        self.representasi = None

    def forward(self, x, edge_index, kembalikan_attention=False):
        h0 = F.dropout(F.relu(self.normalisasi(self.proyeksi(x))),
                       p=self.dropout_input, training=self.training)
        h1, a1 = self.lapisan1(h0, edge_index, kembalikan_attention=True)
        h = h0 + F.dropout(F.elu(h1), p=self.dropout, training=self.training)
        self.representasi = h.detach()
        logits, a2 = self.lapisan2(h, edge_index, kembalikan_attention=True)
        if self.skip_output is not None:
            logits = logits + self.skip_output(h0)
        return (logits, [a1, a2]) if kembalikan_attention else logits

@torch.no_grad()
def evaluasi(model, data, nama_mask):
    """Hitung loss, akurasi, macro-F1, prediksi, dan probabilitas pada satu split."""
    model.eval()
    mask = data[nama_mask]
    logit = model(data["x"], data["edge_index"])[mask]
    y_benar = data["y"][mask]
    y_np = y_benar.cpu().numpy()
    prediksi = logit.argmax(dim=1).cpu().numpy()
    return {
        "loss": F.cross_entropy(logit, y_benar).item(),
        "akurasi": accuracy_score(y_np, prediksi),
        "f1": f1_score(y_np, prediksi, average="macro"),
        "prediksi": prediksi,
        "probabilitas": F.softmax(logit, dim=1).cpu().numpy(),
    }

def latih_model(model, data, lr=0.005, weight_decay=5e-4, maks_epoch=1000, patience=100, tampilkan_tiap=0):
    """Latih full-batch dengan Adam + cross-entropy + early stopping ([1] Bagian 3.3).

    Early stopping: hitungan kesabaran direset bila val macro-F1 membaik.
    Bobot yang dipakai di akhir adalah bobot dengan val macro-F1 tertinggi.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    riwayat = {kunci: [] for kunci in
               ["train_loss", "train_akurasi", "train_f1", "val_loss", "val_akurasi", "val_f1"]}
    f1_terbaik, loss_terbaik = -1.0, float("inf")
    bobot_terbaik, epoch_terbaik, tunggu = None, 0, 0
    waktu_mulai = time.time()

    for epoch in range(1, maks_epoch + 1):
        # --- satu langkah pelatihan
        model.train()
        optimizer.zero_grad()
        logit = model(data["x"], data["edge_index"])
        loss = F.cross_entropy(logit[data["mask_train"]], data["y"][data["mask_train"]])
        loss.backward()
        optimizer.step()

        # --- catat performa
        model.eval()
        with torch.no_grad():
            all_logits = model(data["x"], data["edge_index"])
            def evaluate_mask(mask):
                ll=all_logits[mask]; yy=data["y"][mask]; pp=ll.argmax(1).cpu().numpy(); yy_np=yy.cpu().numpy()
                return {"loss":F.cross_entropy(ll,yy).item(),"akurasi":accuracy_score(yy_np,pp),"f1":f1_score(yy_np,pp,average="macro",labels=[0,1,2],zero_division=0)}
            hasil_train=evaluate_mask(data["mask_train"])
            hasil_val=evaluate_mask(data["mask_val"])
        for split, hasil in [("train", hasil_train), ("val", hasil_val)]:
            for metrik in ["loss", "akurasi", "f1"]:
                riwayat[f"{split}_{metrik}"].append(hasil[metrik])

        # --- simpan bobot terbaik & cek early stopping
        if hasil_val["f1"] > f1_terbaik:
            bobot_terbaik, epoch_terbaik = copy.deepcopy(model.state_dict()), epoch
        membaik = hasil_val["f1"] > f1_terbaik
        loss_terbaik = min(loss_terbaik, hasil_val["loss"])
        f1_terbaik = max(f1_terbaik, hasil_val["f1"])
        tunggu = 0 if membaik else tunggu + 1

        if tampilkan_tiap and (epoch == 1 or epoch % tampilkan_tiap == 0):
            print(f"epoch {epoch:4d} | train loss {hasil_train['loss']:.4f} f1 {hasil_train['f1']:.3f} | "
                  f"val loss {hasil_val['loss']:.4f} f1 {hasil_val['f1']:.3f}")
        if tunggu >= patience:
            break

    model.load_state_dict(bobot_terbaik)
    info = {"epoch_terbaik": epoch_terbaik, "epoch_berhenti": epoch,
            "f1_val_terbaik": f1_terbaik, "detik": time.time() - waktu_mulai}
    if tampilkan_tiap:
        print(f"Berhenti di epoch {epoch}; bobot terbaik dari epoch {epoch_terbaik} "
              f"(val macro-F1 {f1_terbaik:.4f}); {info['detik']:.1f} detik")
    return model, riwayat, info

def bangun_dan_latih(data, konfigurasi, seed, tampilkan_tiap=0):
    """Buat ModelGAT dari dict konfigurasi, lalu latih dengan seed tertentu."""
    atur_seed(seed)
    model = ModelGAT(
        jumlah_fitur=data["x"].size(1),
        jumlah_kelas=3,
        dim_hidden=konfigurasi["dim_hidden"],
        jumlah_head=konfigurasi["jumlah_head"],
        head_keluaran=konfigurasi.get("head_keluaran", 1),
        dropout=konfigurasi["dropout"],
        dropout_input=konfigurasi.get("dropout_input"),
        dropout_attention=konfigurasi.get("dropout_attention"),
        gatv2=konfigurasi.get("gatv2", False),
        residual_output=konfigurasi.get("residual_output", True),
    ).to(data["x"].device)
    return latih_model(model, data, lr=konfigurasi["lr"], weight_decay=konfigurasi["weight_decay"],
                       maks_epoch=konfigurasi["maks_epoch"], patience=konfigurasi["patience"],
                       tampilkan_tiap=tampilkan_tiap)
