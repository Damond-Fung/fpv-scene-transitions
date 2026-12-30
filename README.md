# FPV Scene Transitions · 三维穿越转场

**作者 [Damond-Fung](https://github.com/Damond-Fung)**

用连续相机运动连接多个三维空间。让贝壳的开口成为镜头通道，让鱼群的运动指向下一场景，再用珍珠里的水母呼应开场。

## 使用 Skill

把整个仓库文件夹放入支持 SKILL.md 的工具的技能目录，保留目录名 fpv-scene-transitions。也可以直接阅读 [SKILL.md](SKILL.md)，独立运行示例。

示例请求

> 用 fpv-scene-transitions 设计一次从珊瑚花园到海底星门的穿越。先给出镜头路线，再验证外壳开合时的净空与近景细节。

## 运行示例

下列命令从仓库根目录运行。使用 Python 3.11、支持 OpenGL 4.3 的显卡和带 libx264 的 FFmpeg。生成的视频为无声画面。每次使用空的输出目录，避免覆盖同名文件。

~~~sh
python -m pip install -r requirements.txt
mkdir preview
cd preview
python ../scripts/journey.py 1 6.7 14 25 40 57
~~~

打开 sheet.jpg 检查六个机位。采样时间按秒填写，数量应为三的倍数。继续在 preview 目录运行以下任一命令。

| 目标 | 命令 | 输出 |
|---|---|---|
| 5 秒贝壳开合 | python ../scripts/nacre.py render | silent.mp4 |
| 60 秒海底穿越 | python ../scripts/journey.py render 0 60 | shot0.mp4 |
| 单独渲染第 24 至 29 秒 | python ../scripts/journey.py render 24 29 | shot24.mp4 |

另有 Blender 开合原型。在仓库根目录执行以下命令，输出目录必须尚未存在。

~~~sh
blender -b --factory-startup --python-exit-code 1 -P scripts/iris.py -- iris-demo
~~~

## 更换场景

在 journey.py 里调整 path 的相机关键帧。shell 控制开合，garden 和 fish 组织峡谷，ray 控制蝠鲼翼面，orrery 生成环阵，flower 和 pearl 完成结尾。替换模型后先复看 6.7 秒和 29 秒附近的近景，确认镜头没有切入模型。
