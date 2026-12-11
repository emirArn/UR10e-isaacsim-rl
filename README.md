# 7-DoF UR10e + Festo Lineer Ray + VGC10 Vakum Gripper — Isaac Lab RL & ROS 2 Sim-to-Real

7 eksenli (**1 Festo CMMT lineer ray + 6 eksenli UR10e**) ve **VGC10 vakum tutuculu** endüstriyel robot hücresi için NVIDIA Isaac Lab (RSL-RL / PPO) tabanlı RL kontrol eğitimi ve ROS 2 Humble / Gazebo Harmonic dijital ikiz aktarımı.

> **Önemli Teknik Sabitler (Isaac Lab ↔ ROS 2 %100 Birebir Eşleşik):**
> - **Kontrol Frekansı:** `30 Hz` (`sim.dt = 1/120`, `decimation = 4`)
> - **7 Eklem Sırası:** `["ur10e_base_to_robot_mount", "ur10e_shoulder_pan_joint", "ur10e_shoulder_lift_joint", "ur10e_elbow_joint", "ur10e_wrist_1_joint", "ur10e_wrist_2_joint", "ur10e_wrist_3_joint"]`
> - **VGC10 Vakum Ucu TCP Offset (`ur10e_wrist_3_link` ekseninde):** `(0.185616, 0.202550, 0.000001)` m *(tam vantuz temas ucu)*
> - **VGC10 Tam Aşağı Dik Tutuş Quaternion (`w, x, y, z`):** `(0.6830, -0.1830, 0.6830, -0.1830)`
> - **Gözlem Uzayı (34 Boyut):** `[q(7), q_dot(7), target_pos(3), target_quat_wxyz(4), pos_err(3), rot_err(3), last_action(7)]`
> - **Sim-to-Real Ayarları:** `disable_gravity=True`, `enabled_self_collisions=False`, Festo rayda `DelayedPDActuatorCfg(min_delay=1, max_delay=3)`, `entropy_coef=0.0005`.

---

## Klasör Yapısı

| Dosya / Klasör | Açıklama |
| :--- | :--- |
| `ur10e_ifarlab_vgc10.urdf` + `meshes/` | **Aktif (VGC10 Vakum):** Kawasaki ve AGV hariç tüm hücre + VGC10 vakum (tam **7** hareketli eklem, göreceli mesh yolları) |
| `isaac_lab_cfg_vgc10/` | **Aktif (VGC10):** Isaac Lab 2.0+ için hazır eğitim paketi (`Isaac-Reach-UR10e-VGC10-v0`) |
| `rl_controller_node.py` | 30 Hz ROS 2 RL kontrol düğümü + 3 katmanlı Safety Wrapper (EMA, hız kısıtı, Geofence) + `/suction/enable` |
| `pick_and_place_demo.py` | Gazebo Harmonic'te VGC10 ile otonom 7-DoF Pick & Place demosu |
| `conveyor_rl_intercept.py` | Değişken hızlı konveyörde `RedCube` dinamik yakalama + bırakma demosu |
| `test_30hz_streaming.py` | 30 Hz trajectory streaming doğrulama testi |
| `ur10e_ifarlab_cell.urdf` + `isaac_lab_cfg/` | *(Arşiv — OnRobot 2FG7)* İleride gerekirse `--gripper 2fg7` ile kullanılabilir |
| `policy_yonelim.pt` / `policy_saf_rl.pt` | *(Arşiv — 2FG7 ile eğitilmiş önceki modeller)* |

---

## BÖLÜM 1 — Isaac Lab'de VGC10 Modeli Eğitme ve `policy.pt` Alma (Eğitim PC / RTX 5070)

### Adım 1.1: URDF → USD Dönüşümü
Repo klasörüne girip VGC10 URDF'ini Isaac Lab dönüştürücüsüyle `.usd`'ye çevir (`--fix-base --merge-joints` şart):
```bash
./isaaclab.sh -p scripts/tools/convert_urdf.py \
  /path/to/repo/ur10e_ifarlab_vgc10.urdf \
  /path/to/repo/ur10e_ifarlab_vgc10.usd \
  --fix-base --merge-joints
```

### Adım 1.2: Eğitim Config'ini Isaac Lab'e Kopyala ve `USD_PATH` Güncelle
1. `isaac_lab_cfg_vgc10` klasörünü Isaac Lab içine kopyala:
   ```bash
   cp -r isaac_lab_cfg_vgc10 <ISAACLAB_DIZINI>/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/config/ur10e_vgc10
   ```
2. `ur10e_7dof_vgc10_env_cfg.py` dosyasında **43. satırdaki `USD_PATH`** değerini az önce oluşturduğun `ur10e_ifarlab_vgc10.usd` tam yoluyla değiştir.

### Adım 1.3: Eğit ve Saf `policy.pt` Dışa Aktar
```bash
# 1) Eğitim (RTX 5070'te ~15 dk, 4000 iterasyon)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Reach-UR10e-VGC10-v0 --num_envs 2048 --headless

# 2) 3D İzleme ve Otomatik policy.pt Export
# (logs/rsl_rl/ur10e_7dof_vgc10/<tarih>/exported/policy.pt dosyasını otomatik oluşturur)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Reach-UR10e-VGC10-Play-v0 --num_envs 16 \
  --checkpoint logs/rsl_rl/ur10e_7dof_vgc10/<EN_SON_TARIH>/model_3999.pt
```
Oluşan `exported/policy.pt` dosyasını bu repo klasörüne `policy_vgc10.pt` adıyla kopyala.

---

## BÖLÜM 2 — Gazebo Harmonic Dijital İkizinde Adım Adım Test (ROS 2 Humble PC)

> **Not:** Conda `base` (Python 3.14) açıksa ROS 2 Humble Python 3.10 istediği için betikleri mutlaka `/usr/bin/python3` ile çalıştır.

### Terminal 1 — Gazebo Dijital İkizini Vakum Gripper ile Başlat
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
ros2 launch my_robot_cell_control hil_test_whole_unified.launch.py \
  use_vacuum_gripper:=true use_fake_hardware:=true launch_rviz:=false
```
*(Gazebo açılıp konveyör ve `RedCube` spawn olana kadar **~30 saniye** bekle.)*

### Terminal 2 — 7-DoF RL Kontrolcüyü Başlat (30 Hz, VGC10)
```bash
source /opt/ros/humble/setup.bash
pkill -f real_to_sim_bridge
/usr/bin/python3 rl_controller_node.py \
  --sim \
  --gripper vgc10 \
  --policy policy_vgc10.pt \
  --horizon 0.06 --ema-alpha 0.45 \
  --max-rail-vel 1.0 --max-joint-vel 2.0
```

### Terminal 3 — Test Senaryoları

#### Test A — Manuel Tek Hedef Doğrulaması (`/target_pose`)
Robotun VGC10 vakum ucunu tam aşağı dik şekilde `[0.65, 0.50, 1.05]` noktasına gönderir; Terminal 2'de `pos_err < 2 cm` ve `rot_err < 0.15 rad` olduğunu doğrula:
```bash
source /opt/ros/humble/setup.bash
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'world'}, pose: {position: {x: 0.65, y: 0.50, z: 1.05}, orientation: {w: 0.6830, x: -0.1830, y: 0.6830, z: -0.1830}}}"
```

#### Test B — Otonom Sabit Pick & Place (Vakumla Al → 2m Rayda Taşı → Bırak)
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
/usr/bin/python3 pick_and_place_demo.py --gripper vgc10 --pick-x 0.649 --pick-y 0.085 --pick-z 0.885
```
*(Vakum `/suction/enable` topic'i üzerinden otomatik açılıp kapanır.)*

#### Test C — Değişken Hızlı Konveyörde Dinamik `RedCube` Yakalama
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
/usr/bin/python3 conveyor_rl_intercept.py \
  --gripper vgc10 \
  --object-name RedCube \
  --power 5.0 --lead-time 0.08 --variable-speed
```

---

## BÖLÜM 3 — Gerçek UR10e + Festo Ray + VGC10 Testi (Güvenlik Protokolü)
Gazebo testleri doğrulandıktan sonra gerçek donanımda **`--sim` olmadan** ve **düşük hız limitleriyle** başlat (Teach Pendant hızı %10–20 + E-Stop elde):
```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 rl_controller_node.py \
  --gripper vgc10 \
  --policy policy_vgc10.pt \
  --horizon 0.06 --ema-alpha 0.35 \
  --max-rail-vel 0.10 --max-joint-vel 0.25
```
Önce boşlukta sabit bir `/target_pose` (ör. `z: 1.15`) vererek hareketi doğrula, ardından masa/konveyör üzerindeki hedefe geç.
