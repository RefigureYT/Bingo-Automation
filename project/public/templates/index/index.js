// Main UI logic para upload / câmera / drag-and-drop

const form = document.getElementById('upload-form');
const fileInput = document.getElementById('file-input');
const dropzone = document.getElementById('dropzone');
const btnCamera = document.getElementById('btn-camera');
const btnFile = document.getElementById('btn-file');
const btnSubmit = document.getElementById('btn-submit');
const previewContainer = document.getElementById('preview-container');
const previewImage = document.getElementById('preview-image');
const statusEl = document.getElementById('status');
const resultEl = document.getElementById('result');

let currentFile = null;

// --------------------------
// Helpers
// --------------------------
function setStatus(message, type = null) {
    statusEl.textContent = message || '';
    statusEl.classList.remove('is-error', 'is-success');
    if (type) statusEl.classList.add(`is-${type}`);
}

function enableSubmit(enable) {
    btnSubmit.disabled = !enable;
}

function showPreview(file) {
    if (!file) {
        previewContainer.hidden = true;
        previewImage.src = '';
        return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        previewContainer.hidden = false;
    };
    reader.readAsDataURL(file);
}

// --------------------------
// Seleção de arquivo
// --------------------------
function handleFile(file) {
    if (!file) return;

    if (!file.type.startsWith('image/')) {
        setStatus('Envie apenas arquivos de imagem.', 'error');
        currentFile = null;
        enableSubmit(false);
        showPreview(null);
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        setStatus('Arquivo muito grande. Limite: 10 MB.', 'error');
        currentFile = null;
        enableSubmit(false);
        showPreview(null);
        return;
    }

    currentFile = file;
    showPreview(file);
    enableSubmit(true);
    setStatus(`Arquivo selecionado: ${file.name}`, 'success');
}

// input normal
fileInput.addEventListener('change', () => {
    const file = fileInput.files[0];
    handleFile(file);
});

// dropzone: clique
dropzone.addEventListener('click', () => {
    fileInput.click();
});

// drag & drop
['dragenter', 'dragover'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add('is-dragover');
    });
});

['dragleave', 'dragend', 'drop'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove('is-dragover');
    });
});

dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files && files[0]) {
        handleFile(files[0]);
    }
});

// botão "Escolher arquivo" (galeria/arquivos)
btnFile.addEventListener('click', () => {
    // remove capture para alguns browsers não forçarem câmera
    fileInput.removeAttribute('capture');
    fileInput.click();
});

// botão "Usar câmera"
btnCamera.addEventListener('click', () => {
    // dica para mobile usar a câmera traseira (nem todos browsers respeitam)
    fileInput.setAttribute('capture', 'environment');
    fileInput.click();
});

// --------------------------
// Envio para a API
// --------------------------
form.addEventListener('submit', async (e) => {
    e.preventDefault();

    if (!currentFile) {
        setStatus('Selecione uma imagem primeiro.', 'error');
        return;
    }

    const formData = new FormData();
    formData.append('image', currentFile);

    setStatus('Processando cartela...', 'success');
    enableSubmit(false);
    btnSubmit.textContent = 'Processando...';
    resultEl.textContent = '';

    try {
        const resp = await fetch('/api/bingo', {
            method: 'POST',
            body: formData,
        });

        if (!resp.ok) {
            const errData = await resp.json().catch(() => null);
            const msg =
                (errData && (errData.error || errData.detail)) ||
                `Erro HTTP ${resp.status}`;
            throw new Error(msg);
        }

        const data = await resp.json();
        setStatus('Cartela lida com sucesso!', 'success');
        resultEl.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
        console.error(err);
        setStatus(`Erro ao processar cartela: ${err.message}`, 'error');
        resultEl.textContent = '';
    } finally {
        btnSubmit.textContent = 'Ler cartela';
        enableSubmit(!!currentFile);
    }
});
