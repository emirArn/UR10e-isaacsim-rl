# 7-DoF UR10e + Festo Linear Rail — Isaac Lab RL & ROS 2 Gazebo Sim-to-Real

7 eksenli (Festo CMMT lineer ray + UR10e + OnRobot 2FG7) endüstriyel robot hücresi için NVIDIA Isaac Lab (RSL-RL / PPO) tabanlı RL kontrol politikası eğitimi ve ROS 2 Humble / Gazebo Harmonic dijital ikiz aktarımı.

## Klasör Yapısı

| Dosya / Klasör | Açıklama |
| :--- | :--- |
| `ur10e_ifarlab_cell.urdf` + `meshes/` | Kawasaki ve AGV hariç tüm hücrenin (UR10e + Festo ray + OnRobot 2FG7 + ortam) göreceli yollu taşınabilir URDF paketi |
| `ur10e_ifarlab_cell.urdf.xacro` + `export_portable_urdf.py` | Mevcut ROS 2 `.xacro` dosyalarından taşınabilir URDF'i yeniden üreten betik |
| `isaac_lab_cfg/` | Isaac Lab 2.0+ için 30 Hz, 34 boyutlu gözlem, 7 eksenli eğitim konfigürasyonları (`Isaac-Reach-UR10e-7DoF-v0`) |
| `rl_controller_node.py` | 30 Hz ROS 2 RL kontrol düğümü + 3 katmanlı Safety Wrapper (EMA, hız kısıtı, Geofence) + 2FG7 hibrit pick |
| `pick_and_place_demo.py` + `grasp_cylinder.sdf` | Gazebo Harmonic üzerinde mavi silindir ile otonom 7-DoF Pick & Place demosu |
| `conveyor_rl_intercept.py` | Değişken hızlı konveyörde dinamik yakalama (v2) test köprüsü |
| `test_30hz_streaming.py` | 30 Hz trajectory streaming doğrulama testi |
| `v3_scheduler/` | Çoklu nesne konveyör çizelgeleme (PPO) simülatörü ve 4'lü kıyaslama testi |
| `policy_yonelim.pt` | RL + DLS Jacobian hibrit model (Gazebo'da `0.03–0.39 cm`, `< 1°` hassasiyet) |
| `policy_saf_rl.pt` | Saf RL modeli (`model_4497`, `0.23 ms` CPU çıkarım, `--z-offset -0.065` ile `1.4 cm`) |

## Hızlı Çalıştırma (Gazebo Harmonic — Pick & Place)

**Terminal 1 — Gazebo Dijital İkizi** *(açılınca ~30 sn bekle)*:
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
ros2 launch my_robot_cell_control hil_test_whole_unified.launch.py use_gripper:=true use_fake_hardware:=true launch_rviz:=false
```

**Terminal 2 — 7-DoF RL Kontrolcü (30 Hz):**
```bash
source /opt/ros/humble/setup.bash
pkill -f real_to_sim_bridge
/usr/bin/python3 rl_controller_node.py \
  --sim \
  --policy policy_yonelim.pt \
  --horizon 0.06 --ema-alpha 0.45 \
  --max-rail-vel 1.0 --max-joint-vel 2.0
```

**Terminal 3 — Mavi Silindir Spawn + Otonom Pick & Place:**
```bash
source /opt/ros/humble/setup.bash && source ~/colcon_ws/install/setup.bash
ros2 run ros_gz_sim create -world cem -file grasp_cylinder.sdf -name GraspCylinder -x 0.65 -y 0.35 -z 0.92
/usr/bin/python3 pick_and_place_demo.py
```

## Isaac Lab'de URDF → USD Dönüşümü
```bash
./isaaclab.sh -p scripts/tools/convert_urdf.py \
  ur10e_ifarlab_cell.urdf \
  ur10e_ifarlab_cell.usd \
  --fix-base --merge-joints
```
