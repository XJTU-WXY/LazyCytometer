<div class="title" align=center>
    <img src="./doc/logo.png" width=500>
    <br>
    <p>
        <img src="https://img.shields.io/badge/license-%20%20GNU%20GPLv3%20-orange?style=plastic">
        <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff">
        <img src="https://img.shields.io/badge/Gradio-F97316?logo=Gradio&logoColor=white">
    	<img src="https://img.shields.io/badge/YOLO-111F68?logo=yolo&logoColor=fff">
        <img src="https://img.shields.io/github/stars/XJTU-WXY/LazyCytometer?style=social">
    </p>

</div>

## 🚩 简介
一个血球计数板显微照片自动细胞计数工具，具有如下特性：
- [x] 基于在 4k+ 张细胞显微照片数据集上微调的 YOLO26n 轻量级目标检测模型，可在边缘设备上快速推理。
- [x] 支持鉴别经台盼蓝染色的死细胞，自动计算细胞存活率并排除死细胞。
- [x] 基于 Gradio WebUI，支持直接粘贴显微镜图像截图进行识别，支持根据铺板计划计算细胞悬液稀释方案。

这是一个实验性项目，检出率和检测准确度均不保证，使用风险自负，请以自行观察手动计数结果为主。
## 💻 演示
![](./doc/screenshot.png)

## 🔑 使用方法
1. 启动`webui.exe`，等待浏览器自动弹出 WebUI。
2. 使用倒置显微镜影像采集软件拍摄血球计数板的计数区域，并用截图软件截取需要计数的部分。
3. 在 WebUI 中`显微照片`处粘贴显微图像，并点击`开始检测`，即可得到该区域的细胞计数结果，绿框标示未经染色的细胞或经台盼蓝染色的活细胞，红框标示经台盼蓝染色的死细胞。如果对检测结果不满意，可以：
   1. 改变识别置信度阈值：当有很多应该被计数的细胞没有检测出来时，调低阈值；当有很多杂质或细胞碎片被计入时，调高阈值。
   2. 手动调整计数：计数结果框支持手动调整，可自行观察并增减细胞数量。
4. 计数四角的四个区域后，设置细胞稀释倍数，点击`计算细胞浓度`，自动按 四个区域的均值 × 稀释倍数 × 10<sup>4</sup> 计算最终细胞浓度。
5. 设置铺板计划，建议多设1~2个冗余孔，点击`计算铺板计划`即可提供细胞悬液稀释方案。

## ⚖ 开源协议
本项目基于 [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html) 开源.
  
*Open source leads the world to a brighter future!*
