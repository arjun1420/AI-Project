const imageInput = document.getElementById('imageInput');
const imagePreview = document.getElementById('imagePreview');
const previewArea = document.getElementById('previewArea');
const previewState = document.getElementById('previewState');
const fileName = document.getElementById('fileName');
const analyzeButton = document.getElementById('analyzeButton');
const resultPanel = document.getElementById('resultPanel');
const errorMessage = document.getElementById('errorMessage');
let selectedFile = null;
let previewUrl = null;

imageInput.addEventListener('change', () => {
  const file = imageInput.files && imageInput.files[0];
  resultPanel.hidden = true;
  errorMessage.hidden = true;
  if (!file) return;

  const validType = ['image/png', 'image/jpeg'].includes(file.type);
  if (!validType || file.size > 8 * 1024 * 1024) {
    selectedFile = null;
    analyzeButton.disabled = true;
    showError(!validType ? 'Please choose a PNG or JPG image.' : 'The image is larger than 8 MB.');
    imageInput.value = '';
    return;
  }

  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  imagePreview.hidden = false;
  previewArea.querySelector('.empty-preview').hidden = true;
  previewState.textContent = 'IMAGE SELECTED';
  fileName.textContent = file.name;
  analyzeButton.disabled = false;
});

analyzeButton.addEventListener('click', async () => {
  if (!selectedFile) return;
  const body = new FormData();
  body.append('image', selectedFile);
  analyzeButton.disabled = true;
  analyzeButton.innerHTML = 'Analyzing… <span>⌁</span>';
  resultPanel.hidden = true;
  errorMessage.hidden = true;

  try {
    const response = await fetch('/predict', { method: 'POST', body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Unable to analyze this image.');

    const infected = data.label === 'Parasitized';
    document.getElementById('resultMark').textContent = infected ? '!' : '✓';
    document.getElementById('resultMark').className = `result-mark ${infected ? 'infected' : 'clear'}`;
    document.getElementById('resultTitle').textContent = data.display_label;
    document.getElementById('resultDescription').textContent = infected
      ? 'The model assigned this image to the Parasitized class.'
      : 'The model assigned this image to the Uninfected class.';
    document.getElementById('confidenceBar').style.width = `${data.confidence}%`;
    document.getElementById('confidenceValue').textContent = `${data.confidence}%`;
    document.getElementById('resultNotice').textContent = data.notice;
    resultPanel.hidden = false;
    resultPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (error) {
    showError(error.message);
  } finally {
    analyzeButton.disabled = !selectedFile;
    analyzeButton.innerHTML = 'Analyze image <span>→</span>';
  }
});

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}
