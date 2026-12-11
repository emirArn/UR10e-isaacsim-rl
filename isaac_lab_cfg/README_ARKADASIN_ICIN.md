# Arkadaşının Yapacağı Tek Şey (Isaac Lab Config Kurulumu)

Bu klasör (`isaac_lab_cfg`) bizim 7 eksenli robotun tüm eğitim ayarlarını içerir ve ROS 2 tarafındaki `rl_controller_node.py` ile **%100 uyumludur** (30 Hz, 34 boyutlu gözlem, 7 eklem sırası, `ur10e_gripper_tcp` offset'i, 3 aktüatör grubu).

## 1. Bu Klasörü Isaac Lab İçine Kopyala
Bu `isaac_lab_cfg` klasörünü Isaac Lab kurulu dizindeki reach görevlerinin yanına `ur10e_7dof` adıyla kopyala:
```bash
cp -r isaac_lab_cfg <ISAACLAB_DIZINI>/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/config/ur10e_7dof
```

## 2. Düzelteceğin TEK Zorunlu Satır
`ur10e_7dof_reach_env_cfg.py` dosyasının en üstündeki **43. satırda** bulunan `USD_PATH` yolunu kendi bilgisayarındaki `.usd` dosyasının tam yoluyla değiştir:
```python
USD_PATH = "/home/SENIN_KULLANICI_ADIN/.../ur10e_ifarlab_cell.usd"
```

## 3. Eğitimi Başlat, İzle ve `policy.pt` Al
```bash
# 1) Eğitim (2048 paralel ortam, ekransız — ~10-15 dk)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Reach-UR10e-7DoF-v0 --num_envs 2048 --headless

# 2) 3D İzleme ve Otomatik policy.pt Dışa Aktarma
# (Isaac Lab'in play.py betiği çalıştığında logs/rsl_rl/ur10e_7dof_reach/<tarih>/exported/policy.pt dosyasını otomatik üretir!)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Reach-UR10e-7DoF-Play-v0 --num_envs 16
```

## Dikkat Etmen Gereken 3 Nokta (Hata Çıkarsa)
1. **Hedef kutusu konumu (`CommandsCfg`):** `play.py` ile 3D izlerken kırmızı/yeşil hedef noktaları masa/konveyör dışında veya erişilmez bir yerde çıkarsa, `ur10e_7dof_reach_env_cfg.py` içindeki `pos_x`, `pos_y`, `pos_z` aralıklarını (satır 160-162) hücredeki çalışma alanına göre ayarla.
2. **VRAM dolarsa:** `2048` ortam 12 GB RTX 5070'te belleği doldurursa `--num_envs 1024` ile başlat.
3. **Eski Isaac Lab sürümü (1.x) kurduysan:** Bu dosyalar güncel **Isaac Lab 2.0+** (`isaaclab.*`) içindir. Eğer `ModuleNotFoundError: No module named 'isaaclab'` alırsan `isaaclab.` import'larını `omni.isaac.lab.` yapman gerekir (RTX 5070 için zaten 2.0+ kurmalısın).
