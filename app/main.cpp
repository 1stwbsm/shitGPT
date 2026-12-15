// shitGPT desktop app: Qt 6 Widgets front end for the C engine in shitgpt.c.
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QDoubleSpinBox>
#include <QDragEnterEvent>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontDatabase>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMainWindow>
#include <QMessageBox>
#include <QMimeData>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSettings>
#include <QShortcut>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QStringDecoder>
#include <QTextCursor>
#include <QThread>
#include <QVBoxLayout>

#include <atomic>

#include "shitgpt.h"

// The portable build compiles models/shitgpt.bin in as a Qt resource at this path.
static const QString kBuiltinModel = QStringLiteral(":/shitgpt.bin");
#ifdef SHITGPT_EMBEDDED_MODEL
static const QString kAppTitle = QStringLiteral("shitGPT Portable");
static const QString kSettingsName = QStringLiteral("shitGPT Portable");
#else
static const QString kAppTitle = QStringLiteral("shitGPT");
static const QString kSettingsName = QStringLiteral("shitGPT");
#endif

class MainWindow : public QMainWindow {
public:
    MainWindow() {
        setWindowTitle(kAppTitle);
        setAcceptDrops(true);
        resize(1000, 700);

        // ---- model drop zone ----
        dropLabel = new QLabel;
        dropLabel->setAlignment(Qt::AlignCenter);
        dropLabel->setWordWrap(true);
        dropLabel->setMinimumHeight(64);
        auto *browse = new QPushButton("Browse…");
        connect(browse, &QPushButton::clicked, this, [this] {
            QString f = QFileDialog::getOpenFileName(this, "Open shitGPT model", lastDir(),
                                                     "shitGPT model (*.bin);;All files (*)");
            if (!f.isEmpty()) loadModel(f);
        });
        auto *modelBox = new QGroupBox("Model");
        auto *mb = new QHBoxLayout(modelBox);
        mb->addWidget(dropLabel, 1);
        mb->addWidget(browse);
        setDropStyle(false);

        // ---- config ----
        sg_params d = sg_default_params();
        temperature = dspin(0, 3, 0.05, d.temperature, "0 = always pick the most likely byte");
        topK = new QSpinBox; topK->setRange(0, 257); topK->setValue(d.top_k);
        topK->setSpecialValueText("off"); topK->setToolTip("Only sample from the K most likely bytes");
        topP = dspin(0.01, 1, 0.01, d.top_p, "Nucleus sampling; 1 = off");
        repeatPenalty = dspin(1, 3, 0.05, d.repeat_penalty, "Discourage recently used bytes; 1 = off");
        repeatWindow = new QSpinBox; repeatWindow->setRange(1, 4096); repeatWindow->setValue(d.repeat_window);
        maxTokens = new QSpinBox; maxTokens->setRange(1, 100000); maxTokens->setValue(d.max_tokens);
        maxTokens->setSuffix(" bytes");
        seed = new QSpinBox; seed->setRange(-1, 2147483647); seed->setValue(-1);
        seed->setSpecialValueText("random");
        stopAtEot = new QCheckBox("Stop at <|endoftext|>"); stopAtEot->setChecked(true);
        auto *reset = new QPushButton("Reset defaults");
        connect(reset, &QPushButton::clicked, this, [this] { applyParams(sg_default_params()); });

        auto *cfgBox = new QGroupBox("Settings");
        auto *form = new QFormLayout(cfgBox);
        form->addRow("Temperature", temperature);
        form->addRow("Top-K", topK);
        form->addRow("Top-P", topP);
        form->addRow("Repeat penalty", repeatPenalty);
        form->addRow("Penalty window", repeatWindow);
        form->addRow("Max length", maxTokens);
        form->addRow("Seed", seed);
        form->addRow(stopAtEot);
        form->addRow(reset);

        // ---- prompt + run ----
        QFont mono = QFontDatabase::systemFont(QFontDatabase::FixedFont);
        prompt = new QPlainTextEdit;
        prompt->setPlaceholderText("Type a prompt (or leave empty)…   Ctrl+Enter to run");
        prompt->setFont(mono);
        runBtn = new QPushButton("▶  Run");
        runBtn->setMinimumHeight(36);
        stopBtn = new QPushButton("■  Stop");
        stopBtn->setEnabled(false);
        connect(runBtn, &QPushButton::clicked, this, &MainWindow::run);
        connect(stopBtn, &QPushButton::clicked, this, [this] { stopFlag = true; });
        new QShortcut(QKeySequence("Ctrl+Return"), this, [this] { if (runBtn->isEnabled()) run(); });
        new QShortcut(QKeySequence(Qt::Key_Escape), this, [this] { stopFlag = true; });

        auto *promptBox = new QGroupBox("Prompt");
        auto *pl = new QVBoxLayout(promptBox);
        pl->addWidget(prompt);
        auto *btns = new QHBoxLayout;
        btns->addWidget(runBtn, 1);
        btns->addWidget(stopBtn);
        pl->addLayout(btns);

        output = new QPlainTextEdit;
        output->setReadOnly(true);
        output->setFont(mono);
        auto *outBox = new QGroupBox("Output");
        (new QVBoxLayout(outBox))->addWidget(output);

        auto *right = new QSplitter(Qt::Vertical);
        right->addWidget(promptBox);
        right->addWidget(outBox);
        right->setStretchFactor(0, 1);
        right->setStretchFactor(1, 3);

        auto *left = new QWidget;
        auto *ll = new QVBoxLayout(left);
        ll->setContentsMargins(0, 0, 0, 0);
        ll->addWidget(cfgBox);
        ll->addStretch();
        left->setMaximumWidth(300);

        auto *body = new QHBoxLayout;
        body->addWidget(left);
        body->addWidget(right, 1);
        auto *central = new QWidget;
        auto *root = new QVBoxLayout(central);
        root->addWidget(modelBox);
        root->addLayout(body, 1);
        setCentralWidget(central);

        restoreSettings();
        updateRunEnabled();
    }

    ~MainWindow() override { sg_free(model); }

    void openModel(const QString &path) { loadModel(path); }

protected:
    void dragEnterEvent(QDragEnterEvent *e) override {
        if (!busy && e->mimeData()->hasUrls() && e->mimeData()->urls().first().isLocalFile()) {
            e->acceptProposedAction();
            setDropStyle(true);
        }
    }
    void dragLeaveEvent(QDragLeaveEvent *) override { setDropStyle(false); }
    void dropEvent(QDropEvent *e) override {
        setDropStyle(false);
        loadModel(e->mimeData()->urls().first().toLocalFile());
    }
    void closeEvent(QCloseEvent *e) override {
        stopFlag = true;
        if (worker) worker->wait();
        saveSettings();
        e->accept();
    }

private:
    // widgets
    QLabel *dropLabel;
    QDoubleSpinBox *temperature, *topP, *repeatPenalty;
    QSpinBox *topK, *repeatWindow, *maxTokens, *seed;
    QCheckBox *stopAtEot;
    QPlainTextEdit *prompt, *output;
    QPushButton *runBtn, *stopBtn;
    // state
    sg_model *model = nullptr;
    QString modelPath;
    QThread *worker = nullptr;
    std::atomic<bool> stopFlag{false};
    bool busy = false;
    QStringDecoder utf8{QStringDecoder::Utf8};

    static QDoubleSpinBox *dspin(double lo, double hi, double step, double val, const char *tip) {
        auto *s = new QDoubleSpinBox;
        s->setRange(lo, hi); s->setSingleStep(step); s->setDecimals(2); s->setValue(val);
        s->setToolTip(tip);
        return s;
    }

    void setDropStyle(bool hover) {
        dropLabel->setStyleSheet(QString("QLabel { border: 2px dashed %1; border-radius: 6px; padding: 8px; %2 }")
                                     .arg(hover ? "#3b82f6" : "#888", hover ? "background: rgba(59,130,246,0.12);" : ""));
        if (!model)
            dropLabel->setText("Drop a shitGPT <b>.bin</b> model here, or click Browse");
    }

    QString lastDir() const {
        return modelPath.isEmpty() || modelPath == kBuiltinModel ? QString() : QFileInfo(modelPath).absolutePath();
    }

    void loadModel(const QString &path) {
        if (busy) return;
        // Read through Qt (handles Unicode paths on Windows and the built-in ":/" resource).
        QFile f(path);
        if (!f.open(QIODevice::ReadOnly)) {
            QMessageBox::warning(this, "Couldn't load model", QString("%1\n\n%2").arg(path, f.errorString()));
            return;
        }
        QByteArray bytes = f.readAll();
        char err[512];
        sg_model *m = sg_load_memory(bytes.constData(), (size_t)bytes.size(), err, sizeof err);
        if (!m) {
            QMessageBox::warning(this, "Couldn't load model", QString("%1\n\n%2").arg(path, QString::fromUtf8(err)));
            return;
        }
        sg_free(model);
        model = m;
        modelPath = path;
        sg_info in = sg_get_info(m);
        dropLabel->setText(QString("<b>%1</b><br>%2M params · %3 layers · %4 heads · width %5 · context %6 bytes")
                               .arg(path == kBuiltinModel ? QString("Built-in model")
                                                          : QFileInfo(path).fileName().toHtmlEscaped())
                               .arg(in.n_params / 1e6, 0, 'f', 1)
                               .arg(in.n_layer).arg(in.n_head).arg(in.d).arg(in.ctx));
        dropLabel->setToolTip(path);
        if (path != kBuiltinModel) statusBar()->showMessage("Loaded " + path, 5000);
        updateRunEnabled();
    }

    void updateRunEnabled() {
        runBtn->setEnabled(model && !busy);
        stopBtn->setEnabled(busy);
    }

    sg_params currentParams() const {
        sg_params p = sg_default_params();
        p.temperature = (float)temperature->value();
        p.top_k = topK->value();
        p.top_p = (float)topP->value();
        p.repeat_penalty = (float)repeatPenalty->value();
        p.repeat_window = repeatWindow->value();
        p.max_tokens = maxTokens->value();
        p.seed = seed->value();
        p.stop_at_eot = stopAtEot->isChecked();
        return p;
    }

    void applyParams(const sg_params &p) {
        temperature->setValue(p.temperature);
        topK->setValue(p.top_k);
        topP->setValue(p.top_p);
        repeatPenalty->setValue(p.repeat_penalty);
        repeatWindow->setValue(p.repeat_window);
        maxTokens->setValue(p.max_tokens);
        seed->setValue((int)p.seed);
        stopAtEot->setChecked(p.stop_at_eot);
    }

    void run() {
        if (!model || busy) return;
        busy = true;
        stopFlag = false;
        updateRunEnabled();

        QByteArray text = prompt->toPlainText().toUtf8();
        output->clear();
        QTextCharFormat bold;
        bold.setFontWeight(QFont::Bold);
        QTextCursor c = output->textCursor();
        c.insertText(QString::fromUtf8(text), bold);
        c.setCharFormat(QTextCharFormat());
        output->setTextCursor(c);
        utf8.resetState();

        sg_params p = currentParams();
        statusBar()->showMessage("Generating…");

        // Bytes stream in from the worker thread; decode them on the UI thread.
        // QStringDecoder keeps partial UTF-8 sequences until they complete.
        worker = QThread::create([this, text, p] {
            struct Ctx { MainWindow *w; } ctx{this};
            QElapsedTimer t; t.start();
            int n = sg_generate(model, text.constData(), (size_t)text.size(), &p,
                [](unsigned char b, void *u) -> int {
                    auto *w = static_cast<Ctx *>(u)->w;
                    QMetaObject::invokeMethod(w, [w, b] { w->appendByte(b); }, Qt::QueuedConnection);
                    return w->stopFlag.load() ? 1 : 0;
                }, &ctx);
            double secs = t.elapsed() / 1000.0;
            QMetaObject::invokeMethod(this, [this, n, secs] { finished(n, secs); }, Qt::QueuedConnection);
        });
        connect(worker, &QThread::finished, worker, &QObject::deleteLater);
        worker->start();
    }

    void appendByte(unsigned char b) {
        char ch = (char)b;
        QString s = utf8.decode(QByteArrayView(&ch, 1));
        if (s.isEmpty()) return;
        QTextCursor c = output->textCursor();
        c.movePosition(QTextCursor::End);
        c.insertText(s, QTextCharFormat());  // plain; the prompt above it is bold
        output->setTextCursor(c);
        output->ensureCursorVisible();
    }

    void finished(int n, double secs) {
        worker->wait();
        worker = nullptr;
        busy = false;
        updateRunEnabled();
        statusBar()->showMessage(QString("%1 %2 bytes in %3 s (%4 bytes/s)")
                                     .arg(stopFlag ? "Stopped after" : "Generated")
                                     .arg(n).arg(secs, 0, 'f', 2).arg(secs > 0 ? n / secs : 0, 0, 'f', 0));
    }

    void saveSettings() {
        QSettings s("shitGPT", kSettingsName);
        s.setValue("model", modelPath);
        s.setValue("prompt", prompt->toPlainText());
        sg_params p = currentParams();
        s.setValue("temperature", p.temperature);
        s.setValue("top_k", p.top_k);
        s.setValue("top_p", p.top_p);
        s.setValue("repeat_penalty", p.repeat_penalty);
        s.setValue("repeat_window", p.repeat_window);
        s.setValue("max_tokens", p.max_tokens);
        s.setValue("seed", (qlonglong)p.seed);
        s.setValue("stop_at_eot", (bool)p.stop_at_eot);
    }

    void restoreSettings() {
        QSettings s("shitGPT", kSettingsName);
        sg_params d = sg_default_params(), p = d;
        p.temperature = s.value("temperature", d.temperature).toFloat();
        p.top_k = s.value("top_k", d.top_k).toInt();
        p.top_p = s.value("top_p", d.top_p).toFloat();
        p.repeat_penalty = s.value("repeat_penalty", d.repeat_penalty).toFloat();
        p.repeat_window = s.value("repeat_window", d.repeat_window).toInt();
        p.max_tokens = s.value("max_tokens", d.max_tokens).toInt();
        p.seed = s.value("seed", (qlonglong)d.seed).toLongLong();
        p.stop_at_eot = s.value("stop_at_eot", (bool)d.stop_at_eot).toBool();
        applyParams(p);
        prompt->setPlainText(s.value("prompt").toString());
        QString last = s.value("model").toString();
#ifdef SHITGPT_EMBEDDED_MODEL
        // Portable build: the model is compiled in. Reopen a dropped-in one if it's still there.
        if (last.isEmpty() || last == kBuiltinModel || !QFileInfo::exists(last)) last = kBuiltinModel;
#endif
        if (!last.isEmpty() && QFile::exists(last)) loadModel(last);
    }
};

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    app.setApplicationName(kAppTitle);
    MainWindow w;
    const QStringList args = QCoreApplication::arguments();  // Unicode-safe on Windows
    if (args.size() > 1) w.openModel(args[1]);               // shitgpt-gui model.bin
    w.show();
    return app.exec();
}
