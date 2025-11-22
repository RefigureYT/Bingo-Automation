const express = require('express');
const multer = require('multer');
const path = require('path');
const os = require('os');
const { spawn } = require('child_process');

const app = express();
const PORT = process.env.PORT || 3000;

// ---------- Static & index.html ----------

// serve /public (CSS, JS, etc.)
app.use('/public', express.static(path.join(__dirname, 'public')));

// rota raiz entrega o index.html em /public/templates/
app.get('/', (req, res) => {
    res.sendFile(
        path.join(__dirname, 'public', 'templates', 'index', 'index.html'),
    );
});

// ---------- Upload de imagem ----------

const upload = multer({
    dest: path.join(__dirname, 'uploads'),
    limits: { fileSize: 10 * 1024 * 1024 }, // 10 MB
});

// POST /api/bingo com campo "image"
app.post('/api/bingo', upload.single('image'), (req, res) => {
    if (!req.file) {
        return res.status(400).json({ error: 'Nenhum arquivo enviado' });
    }

    const imagePath = req.file.path;
    const pythonCmd = process.env.PYTHON || 'python'; // ou 'python3'
    const scriptPath = path.join(__dirname, 'src', 'bingo_preprocess.py');

    // importante: cwd = src para o import bingo_ocr funcionar
    const py = spawn(pythonCmd, [scriptPath, imagePath], {
        cwd: path.join(__dirname, 'src'),
    });

    let stdout = '';
    let stderr = '';

    py.stdout.on('data', (data) => {
        const text = data.toString();
        console.log('[PYTHON STDOUT]', text.trim());
        stdout += text;
    });

    py.stderr.on('data', (data) => {
        const text = data.toString();
        console.error('[PYTHON STDERR]', text.trim());
        stderr += text;
    });

    py.on('close', (code) => {
        if (code !== 0) {
            console.error('Erro no Python:', stderr);
            return res.status(500).json({
                error: 'Falha ao processar a imagem no Python',
                detail: stderr,
            });
        }

        try {
            // o bingo_preprocess.py só imprime JSON no stdout
            const result = JSON.parse(stdout.trim());
            return res.json(result);
        } catch (err) {
            console.error(
                'Erro ao parsear JSON do Python:',
                err,
                '\nstdout:',
                stdout,
            );
            return res.status(500).json({
                error: 'Resposta inválida do Python',
                detail: stdout,
            });
        }
    });
});

// ---------- Start (LAN friendly) ----------

function getLocalIPs() {
    const nets = os.networkInterfaces();
    const results = [];

    for (const name of Object.keys(nets)) {
        for (const net of nets[name]) {
            // IPv4 não interno
            if (net.family === 'IPv4' && !net.internal) {
                results.push(net.address);
            }
        }
    }
    return results;
}

app.listen(PORT, '0.0.0.0', () => {
    const ips = getLocalIPs();

    console.log('\nServidor rodando:');
    console.log(` - Local:  http://localhost:${PORT}`);

    if (ips.length) {
        ips.forEach((ip) => {
            console.log(` - LAN:    http://${ip}:${PORT}`);
        });
    } else {
        console.log(
            'Não foi possível detectar IP da LAN. Verifique o IP da máquina manualmente.',
        );
    }

    console.log('\nPressione CTRL+C para encerrar.');
});
