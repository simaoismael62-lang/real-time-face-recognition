# -*- coding: utf-8 -*-
"""
本地人脸考勤系统（优化版）
功能：摄像头预览、中文姓名人脸注册、CLAHE光线均衡、LBPH训练、连续帧防误判识别、CSV考勤记录。
仅用于获得明确授权的人员；请勿用于隐蔽监控或未经同意的身份识别。
"""
import os
import re
import sys
import csv
import time
import shutil
import tempfile
import platform
import subprocess
import threading
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "faces")
MODEL_PATH = os.path.join(BASE_DIR, "face_model.yml")
LABELS_PATH = os.path.join(BASE_DIR, "labels.csv")
ATTENDANCE_PATH = os.path.join(BASE_DIR, "attendance.csv")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

CAMERA_INDEX = 0
SAMPLES_TO_CAPTURE = 20
RECOGNITION_THRESHOLD = 65.0  # LBPH越低越相似；启用CLAHE后建议保持在 55~70 之间
CONFIRM_FRAMES_REQUIRED = 5   # 连续识别到同一人的帧数阈值，防止单帧误触发


def ensure_files():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(ATTENDANCE_PATH):
        with open(ATTENDANCE_PATH, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(["姓名", "日期", "时间", "识别距离"])


def imread_unicode(filepath, flags=cv2.IMREAD_GRAYSCALE):
    """支持中文路径的图片读取"""
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(filepath, img):
    """支持中文路径的图片保存"""
    try:
        ext = os.path.splitext(filepath)[1] or ".jpg"
        ok, buf = cv2.imencode(ext, img)
        if ok:
            buf.tofile(filepath)
            return True
    except Exception:
        pass
    return False


def _is_ascii_path(path):
    try:
        path.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _get_ascii_temp_dir():
    """获取纯 ASCII 路径的临时目录，兼容 OpenCV C++ 文件读写接口"""
    candidates = [tempfile.gettempdir()]
    if platform.system() == "Windows":
        sys_drive = os.environ.get("SystemDrive", "C:") + os.sep
        candidates.append(os.path.join(sys_drive, "Temp"))
    for d in candidates:
        if d and _is_ascii_path(d):
            os.makedirs(d, exist_ok=True)
            return d
    return tempfile.gettempdir()


def load_cascade_unicode(cascade_path):
    """支持中文路径加载 Haar 人脸检测模型"""
    if _is_ascii_path(cascade_path):
        detector = cv2.CascadeClassifier(cascade_path)
        if not detector.empty():
            return detector
    detector = cv2.CascadeClassifier()
    try:
        with open(cascade_path, "r", encoding="utf-8") as f:
            xml_data = f.read()
        fs = cv2.FileStorage(xml_data, cv2.FileStorage_READ | cv2.FileStorage_MEMORY)
        if fs.isOpened():
            detector.read(fs.getFirstTopLevelNode())
            fs.release()
    except Exception:
        pass
    return detector


def write_model_unicode(recognizer, filepath):
    """支持中文路径保存 LBPH 模型"""
    if _is_ascii_path(filepath):
        recognizer.write(filepath)
        return
    tmp_dir = _get_ascii_temp_dir()
    fd, tmp_path = tempfile.mkstemp(suffix=".yml", dir=tmp_dir)
    os.close(fd)
    try:
        recognizer.write(tmp_path)
        shutil.copyfile(tmp_path, filepath)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def read_model_unicode(recognizer, filepath):
    """支持中文路径读取 LBPH 模型"""
    if _is_ascii_path(filepath):
        recognizer.read(filepath)
        return
    tmp_dir = _get_ascii_temp_dir()
    fd, tmp_path = tempfile.mkstemp(suffix=".yml", dir=tmp_dir)
    os.close(fd)
    try:
        shutil.copyfile(filepath, tmp_path)
        recognizer.read(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_chinese_font(size=20):
    """跨平台获取中文字体，用于画面标签绘制"""
    system = platform.system()
    candidates = []
    if system == "Windows":
        candidates = [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/simsun.ttc",
        ]
    elif system == "Darwin":
        candidates = [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
        ]
    else:
        candidates = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
    for font_path in candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                continue
    return ImageFont.load_default()


class FaceAttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FaceID 人脸考勤系统 - 优化版")
        self.root.geometry("1000x680")
        self.root.minsize(850, 600)

        ensure_files()
        self.detector = load_cascade_unicode(CASCADE_PATH)
        if self.detector.empty():
            messagebox.showerror("错误", "OpenCV人脸检测模型加载失败。")
            self.root.destroy()
            return

        # 初始化自适应直方图均衡器，缓解光线明暗不均
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.pil_font = get_chinese_font(20)

        self.cap = None
        self.mode = "idle"  # idle / register / attendance
        self.current_name = ""
        self.capture_count = 0
        self.last_marked = {}
        self.recognizer = None
        self.label_to_name = {}
        self.frame_lock = threading.Lock()
        self.current_frame = None

        # 连续帧防误判状态
        self.streak_name = None
        self.streak_count = 0

        self._build_ui()
        self._load_model()
        self._update_video()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _preprocess_face(self, gray_roi):
        """统一的人脸裁剪预处理：缩放 + CLAHE 光照均衡"""
        resized = cv2.resize(gray_roi, (200, 200))
        return self.clahe.apply(resized)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        self.video_label = ttk.Label(left, text="摄像头尚未启动", anchor="center")
        self.video_label.pack(fill="both", expand=True)

        self.status_var = tk.StringVar(value="状态：待机")
        ttk.Label(left, textvariable=self.status_var).pack(anchor="w", pady=(8, 0))

        right = ttk.Frame(main, width=260, padding=(15, 0, 0, 0))
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        ttk.Label(right, text="操作面板", font=("Microsoft YaHei UI", 16, "bold")).pack(anchor="w", pady=(0, 15))
        ttk.Button(right, text="启动摄像头", command=self.start_camera).pack(fill="x", pady=5)
        ttk.Button(right, text="停止摄像头", command=self.stop_camera).pack(fill="x", pady=5)
        ttk.Separator(right).pack(fill="x", pady=12)

        ttk.Label(right, text="人员注册", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
        ttk.Button(right, text="注册新人员并采集人脸", command=self.register_person).pack(fill="x", pady=7)
        ttk.Label(right, text="请正对摄像头，保持光线充足。").pack(anchor="w")
        ttk.Separator(right).pack(fill="x", pady=12)

        ttk.Label(right, text="考勤", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
        ttk.Button(right, text="开始人脸考勤", command=self.start_attendance).pack(fill="x", pady=5)
        ttk.Button(right, text="停止考勤", command=self.stop_attendance).pack(fill="x", pady=5)
        ttk.Button(right, text="查看考勤记录", command=self.open_attendance).pack(fill="x", pady=5)
        ttk.Separator(right).pack(fill="x", pady=12)

        ttk.Button(right, text="重新训练识别模型", command=self.train_model).pack(fill="x", pady=5)
        ttk.Button(right, text="退出系统", command=self.close).pack(fill="x", pady=5)

        self.info_var = tk.StringVar(value="尚未加载识别模型")
        ttk.Label(right, textvariable=self.info_var, wraplength=235).pack(anchor="w", pady=15)

        note = ("说明：本程序在本机处理图像，注册照片保存在 faces 文件夹，"
                "考勤记录保存在 attendance.csv。识别结果可能出错，请人工复核。")
        ttk.Label(right, text=note, wraplength=235, foreground="#555").pack(anchor="w", pady=8)

    def start_camera(self):
        if self.cap is not None and self.cap.isOpened():
            return
        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(CAMERA_INDEX)
        else:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if not self.cap.isOpened():
            self.cap = None
            messagebox.showerror("摄像头错误", "无法打开摄像头。请检查权限、连接或 CAMERA_INDEX。")
            return
        self.status_var.set("状态：摄像头已启动")
        self._read_frame()

    def stop_camera(self):
        self.mode = "idle"
        self.streak_name = None
        self.streak_count = 0
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.status_var.set("状态：摄像头已停止")
        self.video_label.configure(image="", text="摄像头尚未启动")
        self.video_label.image = None

    def _read_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return
        ok, frame = self.cap.read()
        if ok:
            frame = cv2.flip(frame, 1)
            with self.frame_lock:
                self.current_frame = frame
        self.root.after(20, self._read_frame)

    def _update_video(self):
        frame = None
        with self.frame_lock:
            if self.current_frame is not None:
                frame = self.current_frame.copy()

        if frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            annotations = []  # 存储待绘制的标签信息 (x, y, text, rgb_color)

            if len(faces) == 0:
                self.streak_name = None
                self.streak_count = 0

            for (x, y, w, h) in faces:
                bgr_color = (0, 200, 0)
                rgb_color = (0, 220, 0)
                label = "已检测到人脸"

                if self.mode == "attendance" and self.recognizer is not None:
                    face_img = self._preprocess_face(gray[y:y+h, x:x+w])
                    try:
                        label_id, confidence = self.recognizer.predict(face_img)
                        name = self.label_to_name.get(label_id, "未知人员")
                        if confidence <= RECOGNITION_THRESHOLD:
                            # 连续帧确认逻辑
                            if name == self.streak_name:
                                self.streak_count += 1
                            else:
                                self.streak_name = name
                                self.streak_count = 1

                            if self.streak_count >= CONFIRM_FRAMES_REQUIRED:
                                label = f"{name} ({confidence:.1f})"
                                self._mark_attendance(name, confidence)
                            else:
                                label = f"确认中: {name} ({self.streak_count}/{CONFIRM_FRAMES_REQUIRED})"
                                bgr_color = (0, 180, 255)
                                rgb_color = (255, 180, 0)
                        else:
                            self.streak_name = None
                            self.streak_count = 0
                            label = f"未知人员 ({confidence:.1f})"
                            bgr_color = (0, 0, 255)
                            rgb_color = (255, 60, 60)
                    except cv2.error:
                        label = "识别异常"
                        bgr_color = (0, 0, 255)
                        rgb_color = (255, 60, 60)

                cv2.rectangle(frame, (x, y), (x + w, y + h), bgr_color, 2)
                annotations.append((x, max(5, y - 28), label, rgb_color))

            # 转换为 PIL 图像以支持中文标签渲染
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

            if annotations:
                draw = ImageDraw.Draw(image)
                for (tx, ty, text, rgb_color) in annotations:
                    draw.text((tx, ty), text, font=self.pil_font, fill=rgb_color)

            # 自适应容器尺寸缩放
            max_w = max(320, self.video_label.winfo_width())
            max_h = max(240, self.video_label.winfo_height())
            image.thumbnail((max_w, max_h))

            photo = ImageTk.PhotoImage(image)
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo

        self.root.after(30, self._update_video)

    def register_person(self):
        if self.cap is None or not self.cap.isOpened():
            messagebox.showwarning("提示", "请先启动摄像头。")
            return
        name = simpledialog.askstring("人员注册", "请输入人员姓名：", parent=self.root)
        if not name or not name.strip():
            return

        # 过滤文件系统非法字符
        clean_name = re.sub(r'[\\/:*?"<>|]', "", name.strip())
        if not clean_name:
            messagebox.showwarning("提示", "姓名包含无效字符，请重新输入。")
            return

        person_dir = os.path.join(DATA_DIR, clean_name)
        os.makedirs(person_dir, exist_ok=True)
        self.current_name = clean_name
        self.capture_count = 0
        self.mode = "register"
        self.status_var.set(f"状态：正在采集 {clean_name} 的人脸，请缓慢转动头部")
        self._capture_samples()

    def _capture_samples(self):
        if self.mode != "register":
            return
        frame = None
        with self.frame_lock:
            if self.current_frame is not None:
                frame = self.current_frame.copy()
        if frame is None:
            self.root.after(100, self._capture_samples)
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, 1.2, 5, minSize=(100, 100))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            face = self._preprocess_face(gray[y:y+h, x:x+w])
            path = os.path.join(
                DATA_DIR,
                self.current_name,
                f"{int(time.time() * 1000)}_{self.capture_count:02d}.jpg",
            )
            if imwrite_unicode(path, face):
                self.capture_count += 1
                self.status_var.set(
                    f"状态：正在采集 {self.current_name}：{self.capture_count}/{SAMPLES_TO_CAPTURE}"
                )

        if self.capture_count >= SAMPLES_TO_CAPTURE:
            self.mode = "idle"
            self.status_var.set(f"状态：{self.current_name} 注册采集完成")
            messagebox.showinfo("采集完成", f"已采集 {self.capture_count} 张照片，接下来训练模型。")
            self.train_model()
        else:
            self.root.after(180, self._capture_samples)

    def train_model(self):
        if not hasattr(cv2, "face"):
            messagebox.showerror(
                "缺少模块",
                "当前OpenCV不含cv2.face。请执行：pip uninstall opencv-python -y，然后安装 opencv-contrib-python。",
            )
            return
        images, labels = [], []
        self.label_to_name = {}
        label_id = 0
        if not os.path.isdir(DATA_DIR):
            messagebox.showwarning("提示", "尚无注册人员。")
            return

        for name in sorted(os.listdir(DATA_DIR)):
            folder = os.path.join(DATA_DIR, name)
            if not os.path.isdir(folder):
                continue
            person_images = []
            for filename in os.listdir(folder):
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = os.path.join(folder, filename)
                img = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    person_images.append(self._preprocess_face(img))
            if person_images:
                self.label_to_name[label_id] = name
                images.extend(person_images)
                labels.extend([label_id] * len(person_images))
                label_id += 1

        if not images:
            messagebox.showwarning("提示", "没有找到有效的人脸照片，请先注册人员。")
            return

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.train(images, np.array(labels, dtype=np.int32))
        write_model_unicode(self.recognizer, MODEL_PATH)
        with open(LABELS_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["标签", "姓名"])
            for k, v in self.label_to_name.items():
                writer.writerow([k, v])
        self.info_var.set(f"模型已训练：{len(self.label_to_name)} 人，{len(images)} 张样本")
        messagebox.showinfo("训练完成", f"模型训练成功！\n人员：{len(self.label_to_name)} 人\n样本：{len(images)} 张")

    def _load_model(self):
        if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
            return
        if not hasattr(cv2, "face"):
            self.info_var.set("缺少cv2.face模块，请安装opencv-contrib-python")
            return
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            read_model_unicode(self.recognizer, MODEL_PATH)
            with open(LABELS_PATH, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    self.label_to_name[int(row["标签"])] = row["姓名"]
            self.info_var.set(f"已加载模型：{len(self.label_to_name)} 人")
        except Exception as e:
            self.info_var.set(f"模型加载失败：{e}")

    def start_attendance(self):
        if self.cap is None or not self.cap.isOpened():
            messagebox.showwarning("提示", "请先启动摄像头。")
            return
        if self.recognizer is None:
            messagebox.showwarning("提示", "请先注册人员并训练识别模型。")
            return
        self.streak_name = None
        self.streak_count = 0
        self.mode = "attendance"
        self.status_var.set("状态：正在进行人脸考勤")

    def stop_attendance(self):
        if self.mode == "attendance":
            self.mode = "idle"
        self.streak_name = None
        self.streak_count = 0
        self.status_var.set("状态：考勤已停止")

    def _mark_attendance(self, name, confidence):
        today = datetime.now().strftime("%Y-%m-%d")
        now = datetime.now()
        if self.last_marked.get(name) == today:
            return
        try:
            with open(ATTENDANCE_PATH, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if any(r.get("姓名") == name and r.get("日期") == today for r in rows):
                self.last_marked[name] = today
                return
        except (OSError, csv.Error):
            pass
        with open(ATTENDANCE_PATH, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([name, today, now.strftime("%H:%M:%S"), f"{confidence:.2f}"])
        self.last_marked[name] = today
        self.status_var.set(f"状态：{name} 签到成功（{now.strftime('%H:%M:%S')}）")

    def open_attendance(self):
        if not os.path.exists(ATTENDANCE_PATH):
            messagebox.showinfo("考勤记录", "暂无记录。")
            return
        try:
            system = platform.system()
            if system == "Windows":
                os.startfile(ATTENDANCE_PATH)
            elif system == "Darwin":
                subprocess.run(["open", ATTENDANCE_PATH], check=False)
            else:
                subprocess.run(["xdg-open", ATTENDANCE_PATH], check=False)
        except Exception:
            messagebox.showinfo("考勤记录位置", ATTENDANCE_PATH)

    def close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceAttendanceApp(root)
    root.mainloop()