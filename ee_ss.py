import sys, numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from PySide6.QtCore import Qt
from PySide6.QtGui import *
from PySide6.QtWidgets import *

APP = "PixelScope"
STYLE = """QWidget{background:#101827;color:#eee;font-size:12px}
QPushButton{background:#26364e;color:white;padding:8px;border-radius:6px}
QPushButton:hover{background:#ec3b6b}
QComboBox,QSpinBox,QTableWidget{background:#202d40;color:white;padding:5px}
QHeaderView::section{background:#26364e;color:white}"""

def rgb(im): return np.array(im.convert("RGB"), dtype=np.uint8)
def pil(a): return Image.fromarray(np.uint8(np.clip(a, 0, 255)))

def fill_table(t, a):
    t.setRowCount(a.shape[0]); t.setColumnCount(a.shape[1])
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            v = a[y, x]
            v = tuple(map(int, v)) if isinstance(v, np.ndarray) else int(v)
            t.setItem(y, x, QTableWidgetItem(str(v)))
    t.resizeColumnsToContents()

class MatrixDialog(QDialog):
    def __init__(self, arrays, title):
        super().__init__()
        self.setWindowTitle("Matrix Operations"); self.resize(850, 500)
        l, row, self.tables = QVBoxLayout(self), QHBoxLayout(), []
        l.addWidget(QLabel(title))
        self.size = QSpinBox(); self.size.setRange(1, 20); self.size.setValue(8)
        l.addWidget(QLabel("Displayed matrix size:")); l.addWidget(self.size)
        for name, a in zip(["Matrix A", "Matrix B", "Result Matrix"], arrays):
            box, t = QVBoxLayout(), QTableWidget()
            box.addWidget(QLabel(name)); box.addWidget(t); row.addLayout(box)
            t.setEditTriggers(QAbstractItemView.NoEditTriggers)
            self.tables.append((t, a))
        l.addLayout(row)
        b = QPushButton("Close"); b.clicked.connect(self.accept); l.addWidget(b)
        self.size.valueChanged.connect(self.refresh); self.refresh()

    def refresh(self):
        n = self.size.value()
        for t, a in self.tables: fill_table(t, a[:n, :n])

class Inspector(QDialog):
    def __init__(self, im):
        super().__init__()
        self.setWindowTitle("Pixel Matrix Inspector"); self.resize(650, 450)
        self.im = im.convert("RGB"); l = QVBoxLayout(self)
        self.mode, self.region, self.size = QComboBox(), QComboBox(), QSpinBox()
        self.mode.addItems(["RGB", "Red", "Green", "Blue", "Grayscale"])
        self.region.addItems(["Top-Left", "Center"])
        self.size.setRange(2, 30); self.size.setValue(10)
        for name, w in [("Channel", self.mode), ("Region", self.region), ("Grid size", self.size)]:
            l.addWidget(QLabel(name)); l.addWidget(w)
        self.table = QTableWidget(); l.addWidget(self.table)
        b = QPushButton("Copy Matrix"); b.clicked.connect(self.copy_matrix); l.addWidget(b)
        for w, signal in [(self.mode, self.mode.currentIndexChanged),
                          (self.region, self.region.currentIndexChanged),
                          (self.size, self.size.valueChanged)]:
            signal.connect(self.refresh)
        self.refresh()

    def refresh(self):
        a, mode, n = np.array(self.im), self.mode.currentText(), self.size.value()
        if mode == "Grayscale": a = np.array(self.im.convert("L"))
        elif mode != "RGB": a = a[:, :, ["Red", "Green", "Blue"].index(mode)]
        h, w = a.shape[:2]
        y = 0 if self.region.currentIndex() == 0 else max(0, h//2-n//2)
        x = 0 if self.region.currentIndex() == 0 else max(0, w//2-n//2)
        fill_table(self.table, a[y:y+n, x:x+n])

    def copy_matrix(self):
        t = self.table
        QApplication.clipboard().setText("\n".join(
            "\t".join(t.item(i, j).text() for j in range(t.columnCount()))
            for i in range(t.rowCount())))

class PixelScope(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP); self.resize(1100, 700)
        self.original = self.current = None
        self.undo_stack, self.redo_stack = [], []
        root = QWidget(); self.setCentralWidget(root)
        main = QHBoxLayout(root)
        self.canvas = QLabel("Open an image to start (Ctrl+O)")
        self.canvas.setAlignment(Qt.AlignCenter); self.canvas.setMinimumSize(400, 300)
        main.addWidget(self.canvas, 1)
        panel = QVBoxLayout(); main.addLayout(panel)

        actions = [
            ("Open Image", self.open_image), ("Save Image", self.save_image),
            ("Grayscale", lambda: self.filter("gray")),
            ("Black", lambda: self.filter("black")),
            ("White", lambda: self.filter("white")),
            ("Sepia", lambda: self.filter("sepia")),
            ("Invert", lambda: self.filter("invert")),
            ("Blur", lambda: self.filter("blur")),
            ("Sharpen", lambda: self.filter("sharp")),
            ("Rotate 90°", lambda: self.transform("rotate")),
            ("Flip Horizontal", lambda: self.transform("flip")),
            ("Resize", self.resize_image), ("Pixelate", self.pixelate),
            ("Pixel Matrix Inspector", self.inspect),
            ("Matrix Operations", self.matrix_operation),
            ("Apply Brightness / Contrast", self.adjust),
            ("Undo", self.undo), ("Redo", self.redo),
            ("Restore Original", self.restore)]
        self.buttons = []
        for name, fn in actions:
            b = QPushButton(name); b.clicked.connect(fn)
            panel.addWidget(b); self.buttons.append(b)

        self.bright, self.contrast = QSlider(Qt.Horizontal), QSlider(Qt.Horizontal)
        for name, w in [("Brightness", self.bright), ("Contrast", self.contrast)]:
            w.setRange(-100, 100); panel.addWidget(QLabel(name)); panel.addWidget(w)
        panel.addStretch(); self.setStyleSheet(STYLE)
        for key, fn in [("Ctrl+O", self.open_image), ("Ctrl+S", self.save_image),
                        ("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                        ("Ctrl+Shift+Z", self.redo)]:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.enable(False)

    def enable(self, state):
        for i, b in enumerate(self.buttons): b.setEnabled(state or i == 0)

    def show_image(self):
        if self.current:
            im = self.current.convert("RGB"); w, h = im.size
            q = QImage(im.tobytes("raw", "RGB"), w, h, w*3, QImage.Format_RGB888).copy()
            self.canvas.setPixmap(QPixmap.fromImage(q).scaled(
                self.canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event): self.show_image()

    def edit(self, im):
        if self.current:
            self.undo_stack.append(self.current.copy())
            self.undo_stack = self.undo_stack[-20:]; self.redo_stack.clear()
        self.current = im.copy(); self.show_image()

    def open_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if p:
            self.original = Image.open(p).convert("RGB")
            self.current = self.original.copy()
            self.undo_stack.clear(); self.redo_stack.clear()
            self.enable(True); self.show_image()

    def save_image(self):
        if self.current:
            p, _ = QFileDialog.getSaveFileName(self, "Save Image", "",
                "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)")
            if p: self.current.save(p)

    def filter(self, k):
        if not self.current: return
        im = self.current.copy()
        if k == "gray": im = ImageOps.grayscale(im).convert("RGB")
        elif k in ("black", "white"):
            a = np.array(ImageOps.grayscale(im), dtype=float)
            im = pil((a-35)*.85 if k == "black" else a*.75+65)
        elif k == "invert": im = ImageOps.invert(im)
        elif k == "blur": im = im.filter(ImageFilter.GaussianBlur(2))
        elif k == "sharp": im = im.filter(ImageFilter.SHARPEN)
        elif k == "sepia":
            a = rgb(im).astype(float)
            im = pil(np.stack([.393*a[:,:,0]+.769*a[:,:,1]+.189*a[:,:,2],
                .349*a[:,:,0]+.686*a[:,:,1]+.168*a[:,:,2],
                .272*a[:,:,0]+.534*a[:,:,1]+.131*a[:,:,2]], axis=2))
        self.edit(im)

    def transform(self, k):
        if self.current:
            self.edit(self.current.transpose(
                Image.Transpose.ROTATE_90 if k == "rotate"
                else Image.Transpose.FLIP_LEFT_RIGHT))

    def resize_image(self):
        if not self.current: return
        w, h = self.current.size
        w, ok = QInputDialog.getInt(self, "Resize", "New width:", w, 1, 10000)
        if ok:
            h, ok = QInputDialog.getInt(self, "Resize", "New height:", h, 1, 10000)
            if ok: self.edit(self.current.resize((w, h), Image.Resampling.LANCZOS))

    def pixelate(self):
        if not self.current: return
        n, ok = QInputDialog.getInt(self, "Pixelate", "Block size:", 10, 2, 100)
        if ok:
            w, h = self.current.size
            small = self.current.resize((max(1, w//n), max(1, h//n)), Image.Resampling.NEAREST)
            self.edit(small.resize((w, h), Image.Resampling.NEAREST))

    def inspect(self):
        if self.current: Inspector(self.current).exec()

    def matrix_operation(self):
        if not self.current: return
        p, _ = QFileDialog.getOpenFileName(self, "Choose Second Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not p: return
        a = rgb(self.current)
        b = rgb(Image.open(p).convert("RGB").resize(self.current.size))
        op, ok = QInputDialog.getItem(self, "Matrix Operation", "Choose operation:",
            ["Addition", "Subtraction", "Multiplication", "Division"], 0, False)
        if not ok: return
        if op == "Addition": r = a.astype(float)+b
        elif op == "Subtraction": r = a.astype(float)-b
        elif op == "Multiplication": r = a.astype(float)*b/255
        else: r = np.divide(a.astype(float)*255, b, out=np.zeros_like(a, dtype=float), where=b != 0)
        r = np.clip(r, 0, 255).astype(np.uint8)
        MatrixDialog([a, b, r], op).exec(); self.edit(pil(r))

    def adjust(self):
        if not self.current: return
        im = ImageEnhance.Brightness(self.current).enhance(max(0, 1+self.bright.value()/100))
        im = ImageEnhance.Contrast(im).enhance(max(0, 1+self.contrast.value()/100))
        self.edit(im); self.bright.setValue(0); self.contrast.setValue(0)

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.current.copy())
            self.current = self.undo_stack.pop(); self.show_image()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.current.copy())
            self.current = self.redo_stack.pop(); self.show_image()

    def restore(self):
        if self.original: self.edit(self.original)

app = QApplication(sys.argv)
window = PixelScope()
window.show()
sys.exit(app.exec())