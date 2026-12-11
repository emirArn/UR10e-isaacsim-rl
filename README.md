# 7-DoF Industrial Manipulator (UR10e + Festo Linear Rail + VGC10) — Isaac Lab RL & ROS 2 Sim-to-Real

Bu depo, 6 eksenli **UR10e** endüstriyel robot kolu, 1 eksenli **Festo CMMT lineer ray** (toplam 7 eksen) ve **VGC10 vakum tutucudan** oluşan endüstriyel hücre için **NVIDIA Isaac Lab (RSL-RL / PPO)** tabanlı Pekiştirmeli Öğrenme (RL) kontrol eğitimi ve **ROS 2 Humble / Gazebo Harmonic** Sim-to-Real dağıtım altyapısını içerir.

---

## Teknik Özellikler ve Sim-to-Real Sözleşmesi

| Parametre | Değer |
| :--- | :--- |
| **Kontrol Frekansı** | `30 Hz` (`sim.dt = 1/120`, `decimation = 4`) |
| **Hareketli Eklemler (7-DoF)** | `ur10e_base_to_robot_mount`, `ur10e_shoulder_pan_joint`, `ur10e_shoulder_lift_joint`, `ur10e_elbow_joint`, `ur10e_wrist_1_joint`, `ur10e_wrist_2_joint`, `ur10e_wrist_3_joint` |
| **Gözlem Uzayı (34 Boyut)** | `[q(7), q_dot(7), target_pos(3), target_quat_wxyz(4), pos_err(3), rot_err(3), last_action(7)]` |
| **Eylem Uzayı (7 Boyut)** | Göreceli eklem pozisyonu (`RelativeJointPositionAction`, ray: `0.02 m`, kol: `0.05 rad`) |
| **VGC10 Vakum TCP Offset (`ur10e_wrist_3_link`)** | `(0.185616, 0.202550, 0.000001)` m *(vantuz temas ucu)* |
| **VGC10 Dikey Tutuş Quaternion (`w, x, y, z`)** | `(0.6830, -0.1830, 0.6830, -0.1830)` |
| **Sim-to-Real Ayarları** | `disable_gravity=True`, `enabled_self_collisions=False`, Festo rayda `DelayedPDActuatorCfg(min_delay=1, max_delay=3)`, `entropy_coef=0.0005` |

---

## Depo Yapısı

| Dosya / Klasör | İçerik |
| :--- | :--- |
| `ur10e_ifarlab_vgc10.urdf` + `meshes/` | VGC10 vakum tutuculu tam hücre URDF modeli (UR10e + Festo ray + VGC10 + masa, konveyör, bariyerler, kabinet, 4 bölmeli kasa; Kawasaki ve AGV hariç, tam 7 hareketli eklem, göreceli mesh yolları) |
| `isaac_lab_cfg_vgc10/` | Isaac Lab 2.0+ için 7-DoF VGC10 eğitim ortamı ve PPO konfigürasyonu (`Isaac-Reach-UR10e-VGC10-v0`) |
| `rl_controller_node.py` | 30 Hz ROS 2 RL kontrol düğümü + 3 katmanlı güvenlik filtresi (EMA, hız kısıtı, Geofence) + `/suction/enable` |
| `pick_and_place_demo.py` | Gazebo Harmonic üzerinde VGC10 vakum ile otonom 7-DoF Pick & Place demosu |
| `conveyor_rl_intercept.py` | Değişken hızlı konveyörde hareketli nesne (`RedCube`) dinamik yakalama demosu |
| `test_30hz_streaming.py` | 30 Hz `JointTrajectory` akış ve takip hatası doğrulama betiği |
| `ur10e_ifarlab_cell.urdf.xacro` + `export_portable_urdf.py` | Kaynak `.xacro` dosyalarından taşınabilir URDF ve `meshes/` üretme betiği |
| `ur10e_ifarlab_cell.urdf` + `isaac_lab_cfg/` | *(Opsiyonel / Arşiv)* OnRobot 2FG7 parmaklı tutucu sürümü (`--gripper 2fg7`) |

---

## 1. URDF → USD Dönüşümü ve Sahne Doğrulaması (Isaac Sim / Isaac Lab)

`ur10e_ifarlab_vgc10.urdf` dosyası Kawasaki ve AGV dışındaki tüm hücre geometrisini göreceli `meshes/` yollarıyla içerir.

### 1.1. USD Dönüşümü
Isaac Lab dizininde aşağıdaki komutla `.usd` dosyası üretilir (`--fix-base` hücre tabanını sabitler, `--merge-joints` hareketsiz çevre linklerini birleştirerek GPU PhysX belleğini optimize eder):

```bash
./isaaclab.sh -p scripts/tools/convert_urdf.py \
  /path/to/repo/ur10e_ifarlab_vgc10.urdf \
  /path/to/repo/ur10e_ifarlab_vgc10.usd \
  --fix-base --merge-joints
```

### 1.2. USD Sahne Doğrulaması (Eğitim Öncesi)
Eğitime geçmeden önce oluşturulan `ur10e_ifarlab_vgc10.usd` dosyası Isaac Sim'de açılarak şu 4 nokta doğrulanmalıdır:
1. Hücre geometrisinin (masa, konveyör, bariyerler, kabinet) eksiksiz ve doğru ölçekte yüklendiği,
2. Robot tabanının sabit olduğu (`--fix-base`),
3. Yalnızca 7 hareketli eklemin (`ur10e_base_to_robot_mount` + 6 UR10e eklemi) bulunduğu,
4. VGC10 vakum tutucu ve vantuz ucunun `ur10e_wrist_3_link` üzerinde doğru konumlandığı.

---

## 2. Isaac Lab RL Eğitimi ve `policy.pt` Dışa Aktarımı

### 2.1. Görev Konfigürasyonunun Kurulumu
1. `isaac_lab_cfg_vgc10` klasörü Isaac Lab görev dizinine kopyalanır:
   ```bash
   cp -r isaac_lab_cfg_vgc10 <ISAACLAB_DIR>/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/config/ur10e_vgc10
   ```
2. `ur10e_7dof_vgc10_env_cfg.py` dosyasında **43. satırdaki `USD_PATH`** değişkeni oluşturulan `ur10e_ifarlab_vgc10.usd` dosyasının tam yoluna güncellenir.

### 2.2. Eğitim ve TorchScript Dışa Aktarımı
```bash
# Headless GPU eğitimi (2048 paralel ortam, 4000 iterasyon)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Reach-UR10e-VGC10-v0 --num_envs 2048 --headless

# 3D görsel doğrulama ve otomatik TorchScript policy.pt dışa aktarımı
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Reach-UR10e-VGC10-Play-v0 --num_envs 16 \
  --checkpoint logs/rsl_rl/ur10e_7dof_vgc10/<RUN_DIR>/model_3999.pt
```

Eğitim sonrasında `logs/rsl_rl/ur10e_7dof_vgc10/<RUN_DIR>/exported/policy.pt` dosyası bu depo dizinine `policy_vgc10.pt` olarak kopyalanır.

---

## 3. Gazebo Harmonic Dijital İkiz Testleri (ROS 2 Humble / Docker)

> **Ön Koşul (Gerekli Dijital İkiz Deposu):**
> Gazebo simülasyonunun (`hil_test_whole_unified.launch.py`) çalışabilmesi için öncelikle ROS 2 Humble + Gazebo Harmonic ortamında (yerel veya Docker konteyneri içinde) aşağıdaki dijital ikiz deposunun `~/colcon_ws/src` altına klonlanıp derlenmiş olması gerekir:
> - **Dijital İkiz Deposu:** `https://github.com/emirArn/VGC10-Vacuum-Gripper.git` (`main` dalı)
> - Ayrıca konteyner/sistem Python'unda CPU PyTorch kurulu olmalıdır:
>   `pip install torch --index-url https://download.pytorch.org/whl/cpu`
>
> **Docker Kullanımı:** Bu depo konteynere `-v /path/to/repo:/rl_repo` ile bağlanıp (veya konteyner içine `git clone` yapılarak) aşağıdaki 3 terminal komutu doğrudan konteyner içinde çalıştırılabilir.
> **Not:** Sistemde farklı bir Conda Python ortamı aktifse, ROS 2 Humble C++ bağlayıcıları (Python 3.10) için düğümler `/usr/bin/python3` ile çalıştırılmalıdır.

### Terminal 1 — Gazebo Dijital İkizinin Başlatılması
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
ros2 launch my_robot_cell_control hil_test_whole_unified.launch.py \
  use_vacuum_gripper:=true use_fake_hardware:=true launch_rviz:=false
```
*(Simülasyon, konveyör ve `RedCube` modellerinin tamamen yüklenmesi için ~30 saniye beklenir.)*

### Terminal 2 — 30 Hz RL Kontrol Düğümünün Başlatılması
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

### Terminal 3 — Doğrulama Senaryoları

#### A. Manuel 6-DoF Hedef Doğrulaması (`/target_pose`)
```bash
source /opt/ros/humble/setup.bash
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'world'}, pose: {position: {x: 0.65, y: 0.50, z: 1.05}, orientation: {w: 0.6830, x: -0.1830, y: 0.6830, z: -0.1830}}}"
```
Beklenen sonuç: Terminal 2 loglarında `pos_err < 2 cm`, `rot_err < 0.15 rad` ve `[LOCKED]` durumu.

#### B. Otonom Sabit Pick & Place (VGC10 Vakum)
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
/usr/bin/python3 pick_and_place_demo.py \
  --gripper vgc10 \
  --pick-x 0.649 --pick-y 0.085 --pick-z 0.885
```

#### C. Değişken Hızlı Konveyörde Dinamik Yakalama (`RedCube`)
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
/usr/bin/python3 conveyor_rl_intercept.py \
  --gripper vgc10 \
  --object-name RedCube \
  --power 5.0 --lead-time 0.08 --variable-speed
```

---

## 4. Gerçek Donanım Dağıtım Protokolü (UR10e + Festo Ray + VGC10)

Gazebo dijital ikizinde doğrulama tamamlandıktan sonra, gerçek donanımda **`--sim` bayrağı olmadan** ve düşük güvenlik hız sınırlarıyla çalıştırılır (Teach Pendant hız limiti %10–20 ve E-Stop hazır bulundurulmalıdır):

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 rl_controller_node.py \
  --gripper vgc10 \
  --policy policy_vgc10.pt \
  --horizon 0.06 --ema-alpha 0.35 \
  --max-rail-vel 0.10 --max-joint-vel 0.25
```
İlk testler masa/konveyör yüzeyinden yüksekte sabit bir `/target_pose` (ör. `z >= 1.15 m`) ile yapılmalı, ardından çalışma alanındaki hedeflere geçilmelidir.
