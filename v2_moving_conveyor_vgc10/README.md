# V2 — Değişken Hızlı Konveyör Takibi (VGC10 Vakum, 37-D Hız Farkındalıklı RL)

Bu versiyon, `v1`'in sabit hedef mimarisini **yüksek hızlı ve değişken hızlı konveyörlerde** dinamik yakalama için genişletir. Robot yalnızca hedefin nerede olduğunu değil, **hangi hızla hareket ettiğini** de doğrudan gözlemler ve TCP hızını bant hızıyla eşleştirir (*velocity matching*).

---

## V1 → V2 Farkları

1. **Hareketli Hedef Üretici (`isaac_lab_cfg/moving_command.py`):**
   - **%75 hareketli konveyör hedefi:** `+Y` yönünde `0.05 – 0.35 m/s` hızla akar ve bölüm ortasında rastgele hız değiştirir (değişken hızlı bant).
   - **%25 sabit hedef (`v = 0`):** Tüm çalışma alanında (`toolkit1..4` dahil) sabit hedef üretir; böylece sabit Pick & Place hassasiyeti korunur.
2. **37 Boyutlu Gözlem Vektörü (`34-D → 37-D`):**
   - İlk 34 boyut `v1` ile birebir aynıdır: `[q(7), qd(7), target_pose(7), pos_err(3), rot_err(3), last_action(7)]`
   - Sona 3 boyutlu **`target_vel = [vx, vy, vz]`** (`m/s`, `world` ekseni) eklenir.
3. **Yakınlık Kapılı Hız Eşleme Ödülü (`reward_vel_matching`):**
   - Vantuz ucu hedefe yaklaştıkça (`< 12 cm`) TCP doğrusal hızının (`v_w3 + omega_w3 x r_offset`) bant hızına eşitlenmesini ödüllendirir.
4. **Otomatik ROS 2 Entegrasyonu:**
   - `ros2/rl_controller_node.py`, yüklenen `.pt` dosyasının `37-D` olduğunu otomatik algılar, `/target_vel` (`geometry_msgs/msg/Vector3Stamped`) dinler ve hareketli hedefte `[LOCKED]` deadband'ini devre dışı bırakır.

---

## 1. Isaac Lab Eğitimi ve Export (`Isaac-Conveyor-UR10e-VGC10-v2`)

1. `v2_moving_conveyor_vgc10/isaac_lab_cfg/` klasörünü Isaac Lab `reach/config/ur10e_vgc10_v2/` altına kopyalayın.
2. `ur10e_7dof_vgc10_v2_env_cfg.py` içindeki `USD_PATH` satırını `v1`'de kullanılan hızlı, 4 statik engel kutulu hafif VGC10 USD yoluna güncelleyin (`replicate_physics=True` varsayılan olarak açıktır).
3. 5000 iterasyon eğitin (~15–20 dk @ RTX 5070) ve **`--checkpoint` ile son modeli açıkça belirterek** export edin:
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Conveyor-UR10e-VGC10-v2 --num_envs 2048 --headless --max_iterations 5000

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Conveyor-UR10e-VGC10-Play-v2 --num_envs 16 --headless \
  --checkpoint logs/rsl_rl/ur10e_7dof_vgc10_v2/<RUN_KLASORU>/model_5000.pt
```
4. Export edilen `exported/policy.pt` dosyasını `v2_moving_conveyor_vgc10/models/policy_vgc10_v2.pt` olarak kaydedin.

---

## 2. Gazebo Harmonic Testi ve `v1 vs v2` Kıyaslaması

### Terminal 1 — Gazebo (~35 sn bekle)
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
ros2 launch my_robot_cell_control hil_test_whole_unified.launch.py \
  use_vacuum_gripper:=true use_fake_hardware:=true launch_rviz:=false
```

### Terminal 2 — 30 Hz RL Kontrolcü (`v2` 37-D otomatik tanınır)
```bash
source /opt/ros/humble/setup.bash
pkill -f real_to_sim_bridge
/usr/bin/python3 ros2/rl_controller_node.py \
  --sim --gripper vgc10 \
  --policy v2_moving_conveyor_vgc10/models/policy_vgc10_v2.pt \
  --horizon 0.06 --ema-alpha 0.45 \
  --max-rail-vel 1.0 --max-joint-vel 2.0
```
*(Açılış logunda `mode=v2 (37-D + target_vel)` yazdığını doğrulayın.)*

### Terminal 3 — Yüksek Hızlı / Değişken Hızlı Konveyör Yakalama (`--v2`)
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
/usr/bin/python3 ros2/conveyor_rl_intercept.py \
  --gripper vgc10 --object-name RedCube \
  --v2 --power 15.0 --variable-speed --target toolkit2
```
> `--v2` bayrağı yapay `--lead-time` tahminini `0.0` yapar; robot yalnızca gerçek anlık konum + `/target_vel` hızıyla saf RL hız eşlemesi yaparak yakalar. Aynı komutu `--power 10, 15, 20, 25, 30` ile `v1` ve `v2` politikalarında çalıştırarak doğrudan hız–başarı oranı kıyaslaması yapabilirsiniz.
