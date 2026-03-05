import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3000;

// Serve static files from the 'dist' directory
app.use(express.static(path.join(__dirname, 'dist')));

// Explicitly handle /models/ - if the file doesn't exist, return 404, NOT index.html
app.use('/models', (req, res, next) => {
  // If the file exists in dist/models, express.static would have served it.
  // If we reach here, it doesn't exist.
  res.status(404).send('Model file not found');
});

// Handle SPA routing: serve index.html for any request that doesn't match a static file
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'dist', 'index.html'));
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
