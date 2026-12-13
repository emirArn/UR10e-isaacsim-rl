# V1 — Sabit 6-DoF Hedef & Pick-and-Place (VGC10 Vakum, 34-D Saf RL)

Bu versiyon, **7-DoF UR10e + Festo Lineer Ray + OnRobot VGC10** hücresi için sabit 6-DoF hedeflere tam dik vakum açısıyla ulaşmayı öğrenen **34 boyutlu saf RL** politikasını içerir.

## Doğrulanmış Gazebo Harmonic Sonuçları (`policy_vgc10_fine.pt`)

- **Tek Nokta Doğrulaması (`/target_pose`):**
  - Konum Hatası (`pos_err`): **`0.40 cm` (4 mm)** — `[LOCKED]`
  - Yönelim Hatası (`rot_err`): **`0.039 rad` (~2.2°)**
  - Z Sarkması: **Sıfır** (`disable_gravity=True`)
  - CPU Çıkarım Süresi: **`0.23 – 0.34 ms`** (30 Hz)
- **Sabit Pick & Place (`RedCube` → `toolkit1..4`):** Tüm 7 aşama ~10 saniyede tamamlandı.
- **Düşük/Orta Hızlı Konveyör (`--power 5.0` → `toolkit2`):** Hareketli `RedCube` ortasından vakumlanıp `toolkit2` bölmesinin merkezine `~4 mm` hata ve `0.007 m/s` yanal hızla bırakıldı.

---

## İçerik

- `isaac_lab_cfg/` — `Isaac-Reach-UR10e-VGC10-v0` Isaac Lab eğitim konfigürasyonu
- `models/policy_vgc10.pt` — 4000 iterasyon taban model (`~1.0 cm`)
- `models/policy_vgc10_fine.pt` — İnce hassasiyet fine-tune modeli (**`0.40 cm` / `2.2°` — önerilen**)

---

## 1. Isaac Lab Eğitimi ve Export (İsteğe Bağlı — Hazır Modeller `models/` İçinde)

1. `v1_static_reach_vgc10/isaac_lab_cfg/` klasörünü Isaac Lab `reach/config/ur10e_vgc10/` altına kopyalayın.
2. `ur10e_7dof_vgc10_env_cfg.py` içindeki `USD_PATH` satırını kendi `ur10e_ifarlab_vgc10.usd` yolunuza güncelleyin (`replicate_physics=True` ve 4 statik engel kutulu hafif eğitim USD'si önerilir).
3. Eğitin ve **`--checkpoint` ile son modeli açıkça belirterek** export edin:
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Reach-UR10e-VGC10-v0 --num_envs 2048 --headless --max_iterations 4000

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Reach-UR10e-VGC10-Play-v0 --num_envs 16 --headless \
  --checkpoint logs/rsl_rl/ur10e_7dof_vgc10/<RUN_KLASORU>/model_4000.pt
```

---

## 2. Gazebo Harmonic Dijital İkiz Testi

### Terminal 1 — Gazebo'yu Başlat (~35 sn bekle)
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
ros2 launch my_robot_cell_control hil_test_whole_unified.launch.py \
  use_vacuum_gripper:=true use_fake_hardware:=true launch_rviz:=false
```

### Terminal 2 — 30 Hz RL Kontrolcü (`v1` Fine-Tune)
```bash
source /opt/ros/humble/setup.bash
pkill -f real_to_sim_bridge
/usr/bin/python3 ros2/rl_controller_node.py \
  --sim --gripper vgc10 \
  --policy v1_static_reach_vgc10/models/policy_vgc10_fine.pt \
  --horizon 0.06 --ema-alpha 0.45 \
  --max-rail-vel 1.0 --max-joint-vel 2.0
```
*(Not: Gazebo açıldıktan ~30 sn sonra `real_to_sim_bridge` doğar; `pkill` komutunun 35 sn geçtikten sonra çalışması gerekir.)*

### Terminal 3 — Doğrulama Senaryoları

**A. Tek Nokta Testi (`4 mm` / `2.2°`):**
```bash
source /opt/ros/humble/setup.bash
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'world'}, pose: {position: {x: 0.65, y: 0.50, z: 1.05}, orientation: {w: 0.6830, x: -0.1830, y: 0.6830, z: -0.1830}}}"
```

**B. Sabit Pick & Place (`toolkit1`..`toolkit4`):**
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
/usr/bin/python3 ros2/pick_and_place_demo.py \
  --gripper vgc10 --pick-x 0.649 --pick-y 0.085 --pick-z 0.878 --target toolkit1
```

**C. Konveyör Yakalama ve `toolkit2`'ye Yerleştirme:**
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
/usr/bin/python3 ros2/conveyor_rl_intercept.py \
  --gripper vgc10 --object-name RedCube --power 5.0 --lead-time 0.08 --target toolkit2
```

---

## 3. Gerçek Donanım Test Protokolü (UR10e + Festo Ray + VGC10)

Teach Pendant hız limiti **%10–20** ve **E-Stop** hazır durumda, `--sim` bayrağı olmadan:
```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 ros2/rl_controller_node.py \
  --gripper vgc10 \
  --policy v1_static_reach_vgc10/models/policy_vgc10_fine.pt \
  --horizon 0.06 --ema-alpha 0.35 \
  --max-rail-vel 0.10 --max-joint-vel 0.25
```
İlk denemeler havada sabit hedeflerle (`z >= 1.15 m`) yapılmalıdır.
