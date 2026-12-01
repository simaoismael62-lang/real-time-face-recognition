FaceID 人脸考勤系统（基础版）

一、环境
建议 Windows 10/11，Python 3.10 或 3.11，电脑自带或USB摄像头。

二、安装
1. 安装 Python，安装时勾选 Add Python to PATH。
2. 在本文件所在文件夹地址栏输入 cmd，回车打开终端。
3. 执行：
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt

三、运行
python face_attendance.py

四、使用
1. 点击“启动摄像头”。
2. 点击“注册新人员并采集人脸”，输入姓名，正对摄像头并缓慢转动头部。
3. 自动采集20张照片并训练模型。
4. 点击“开始人脸考勤”。识别成功后，当天首次识别会写入 attendance.csv。
5. “查看考勤记录”可打开CSV表格。

五、文件说明
faces/       注册人脸照片
face_model.yml 训练后的模型
labels.csv   数字标签与姓名映射
attendance.csv 考勤记录

六、重要提示
- 本程序是教学/原型基础版，不具备可靠的活体检测，照片或屏幕可能欺骗系统。
- LBPH识别阈值需要在实际摄像头、光线和人员条件下测试；误识别时调低阈值，漏识别时可适当调高，但调高会增加误识别风险。
- 不建议将本程序直接用于工资、纪律处分或其他高影响考勤决策；请保留人工核验和补签机制。
- 仅采集已明确同意参与人员的人脸数据。数据保存在本机，限制文件夹访问权限；不需要时删除 faces 文件夹及相关模型/标签文件。
