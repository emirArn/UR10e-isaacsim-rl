# 7-DoF UR10e + Festo Lineer Ray + OnRobot VGC10 — Isaac Lab Sim-to-Real RL

Bu depo, **6 eksenli UR10e robot kolu + 1 eksenli Festo CMMT lineer ray + OnRobot VGC10 vakum tutucu** (toplam **7 hareketli eklem**) için **NVIDIA Isaac Lab (RSL-RL / PPO)** ile eğitilen **%100 saf RL** (IK / MoveIt / Jacobian olmadan) kontrol politikalarının eğitim, dışa aktarma, **ROS 2 Humble + Gazebo Harmonic** dijital ikiz doğrulama ve gerçek donanım dağıtım altyapısını içerir.

---

## Versiyon Özeti (`v1` vs `v2`)

| Versiyon | Klasör | Gözlem | Amaç & Özellikler | Durum |
|---|---|---|---|---|
| **V1 — Sabit Hedef & Pick-and-Place** | [`v1_static_reach_vgc10/`](v1_static_reach_vgc10/README.md) | **34-D** | Sabit 6-DoF hedefe ulaşma, `toolkit1..4` yerleştirme, düşük/orta hızlı konveyör | **Tamamlandı (`4 mm` / `2.2°`, `0.3 ms` CPU)** |
| **V2 — Değişken Hızlı Konveyör** | [`v2_moving_conveyor_vgc10/`](v2_moving_conveyor_vgc10/README.md) | **37-D** | `target_vel(3)` gözlemi + hız eşleme ödülü (`vel_matching`), `0.05–0.35 m/s` değişken hızlı konveyör | **Eğitim & Test Altyapısı Hazır** |
| **Legacy (2FG7)** | `legacy_2fg7/` | 34-D | Önceki OnRobot 2FG7 parmak tutucu deneyleri ve arşiv politikaları | Arşiv |

---

## Depo Yapısı

```text
.
├── README.md                          # Genel mimari, versiyon tablosu ve ön koşullar
├── urdf/                              # Ortak robot + hücre URDF ve mesh dosyaları
│   ├── ur10e_ifarlab_vgc10.urdf       # Aktif VGC10 (7 hareketli eklem, bağımsız/taşınabilir)
│   ├── ur10e_ifarlab_cell.urdf.xacro  # Kaynak xacro şablonu
│   ├── export_portable_urdf.py        # colcon_ws'den taşınabilir URDF üretici
│   └── meshes/                        # Tüm görsel ve çarpışma STL/DAE dosyaları
├── ros2/                              # Ortak ROS 2 / Gazebo + Gerçek Donanım düğümleri
│   ├── rl_controller_node.py          # 30 Hz RL kontrolcü (34-D v1 & 37-D v2 otomatik tanır)
│   ├── pick_and_place_demo.py         # Sabit Pick & Place (toolkit1..4 destekli)
│   ├── conveyor_rl_intercept.py       # Hareketli konveyör yakalama (v1 & v2, toolkit1..4)
│   └── test_30hz_streaming.py         # 30 Hz trajectory akışı doğrulama testi
├── v1_static_reach_vgc10/             # V1 eğitim config'i, eğitilmiş modeller ve rehber
│   ├── README.md
│   ├── isaac_lab_cfg/
│   └── models/                        # policy_vgc10.pt, policy_vgc10_fine.pt
├── v2_moving_conveyor_vgc10/          # V2 hareketli konveyör eğitim config'i ve rehber
│   ├── README.md
│   ├── isaac_lab_cfg/
│   └── models/                        # (policy_vgc10_v2.pt buraya konulur)
└── legacy_2fg7/                       # Eski 2FG7 parmak tutucu denemeleri (arşiv)
```

---

## Sistem Mimarisi ve Teknik Sözleşme

Tüm versiyonlar ortak bir **Sim-to-Real sözleşmesi** paylaşır:
- **Kontrol Frekansı:** `30 Hz` (`sim.dt = 1/120 s`, `decimation = 4`).
- **Kesin 7 Eklem Sırası:**
  `["ur10e_base_to_robot_mount", "ur10e_shoulder_pan_joint", "ur10e_shoulder_lift_joint", "ur10e_elbow_joint", "ur10e_wrist_1_joint", "ur10e_wrist_2_joint", "ur10e_wrist_3_joint"]`
- **VGC10 Vakum TCP Ofseti (`ur10e_wrist_3_link` yerel ekseninde):** `(0.185616, 0.202550, 0.000001)` m.
- **Tam Dik Aşağı Yönelim (`world`, `wxyz`):** `(0.6830, -0.1830, 0.6830, -0.1830)`.
- **Güvenlik Katmanı (`SafetyWrapper`):** EMA yumuşatma, adım/hız sınırlama, eklem limitleri ve `z > 0.05 m` geofence.
- **Otomatik Versiyon Algılama:** `ros2/rl_controller_node.py` yüklenen `.pt` dosyasının `34-D (v1)` veya `37-D (v2)` olduğunu açılışta otomatik algılar.

---

## Ön Koşullar (Gazebo Dijital İkiz Testi İçin)

1. **Dijital İkiz Deposu (ROS 2 Humble + Gazebo Harmonic, yerel veya Docker):**
   - `https://github.com/emirArn/VGC10-Vacuum-Gripper.git` (`main` dalı) `~/colcon_ws/src` altına klonlanıp derlenmiş olmalıdır.
2. **CPU PyTorch (ROS 2 Python 3.10 ortamında):**
   ```bash
   /usr/bin/python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
3. **URDF → USD Dönüşümü (Isaac Sim / Isaac Lab kurulu eğitim makinesinde):**
   ```bash
   ./isaaclab.sh -p scripts/tools/convert_urdf.py \
     /yol/urdf/ur10e_ifarlab_vgc10.urdf \
     /yol/urdf/ur10e_ifarlab_vgc10.usd \
     --fix-base --merge-joints
   ```
   > **Eğitim Performans İpucu:** `ur10e_ifarlab_vgc10.usd` içindeki hücrenin 76+ çarpışma mesh'i 2048 ortamda PhysX'i yavaşlatır. Eğitim için hücre görsellerini koruyup çarpışma mesh'lerini kaldırmak, yerine **4 basit statik kutu** (ray masası + konveyör gövdesi + 2 yan korkuluk) koymak ve `replicate_physics=True` kullanmak hızı `~100.000 steps/s` (~15 dk) seviyesine çıkarır.

---

## Nereden Başlamalı?

- **Hazır `v1` (`4 mm`) modelini test etmek veya eğitmek için:** [`v1_static_reach_vgc10/README.md`](v1_static_reach_vgc10/README.md)
- **`v2` değişken hızlı konveyör modelini eğitmek ve `v1 vs v2` kıyaslamak için:** [`v2_moving_conveyor_vgc10/README.md`](v2_moving_conveyor_vgc10/README.md)
