/**
 * Exports a legal response or pleading to a clean formatted HTML printable file or DOCX/text file.
 */
export function exportLegalDocument(
  title: string,
  content: string,
  citations: { source_modality?: string; text_excerpt?: string }[] = [],
  metadata?: { court?: string; caseNumber?: string; clientName?: string }
) {
  const courtHeader = metadata?.court ? metadata.court.toUpperCase() : 'BEFORE THE HON’BLE COURT OF RECORD';
  const caseNumberHeader = metadata?.caseNumber ? `CASE NO: ${metadata.caseNumber}` : 'LEGAL MEMORANDUM';
  const clientHeader = metadata?.clientName ? `IN THE MATTER OF: ${metadata.clientName}` : '';
  const dateStr = new Date().toLocaleDateString('en-IN', {
    day: 'numeric',
    month: 'long',
    year: 'numeric',
  });

  const citationsHtml =
    citations.length > 0
      ? `
    <div style="margin-top: 30px; border-top: 2px solid #000; padding-top: 15px;">
      <h3 style="font-size: 13pt; text-transform: uppercase;">Statutory & Case Law Authorities Cited:</h3>
      <ol style="font-size: 11pt; line-height: 1.6;">
        ${citations.map((c) => `<li><strong>${c.source_modality || 'Authority'}:</strong> ${c.text_excerpt || ''}</li>`).join('')}
      </ol>
    </div>`
      : '';

  const printableHtml = `
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>${title}</title>
  <style>
    @page {
      size: A4;
      margin: 25mm 20mm 25mm 25mm; /* Standard Indian court pleading margins */
    }
    body {
      font-family: 'Times New Roman', Times, serif;
      font-size: 12pt;
      line-height: 1.8;
      color: #000;
      background: #fff;
      padding: 20px;
    }
    .court-header {
      text-align: center;
      font-weight: bold;
      font-size: 14pt;
      text-decoration: underline;
      margin-bottom: 20px;
      line-height: 1.4;
    }
    .case-title {
      text-align: center;
      font-weight: bold;
      font-size: 12pt;
      margin-bottom: 25px;
    }
    .content-body {
      text-align: justify;
      white-space: pre-wrap;
    }
    .signature-block {
      margin-top: 50px;
      float: right;
      text-align: right;
      width: 250px;
      border-top: 1px solid #000;
      padding-top: 8px;
      font-weight: bold;
    }
  </style>
</head>
<body>
  <div class="court-header">${courtHeader}</div>
  <div class="case-title">${caseNumberHeader}<br>${clientHeader}</div>
  <div style="font-style: italic; margin-bottom: 20px;">DATED: ${dateStr}</div>
  <div class="content-body">${content}</div>
  ${citationsHtml}
  <div class="signature-block">
    ADVOCATE FOR THE PETITIONER / CLAIMANT<br>
    LEGAL COUNSEL
  </div>
</body>
</html>
  `;

  const blob = new Blob([printableHtml], { type: 'text/html' });
  const url = URL.createObjectURL(blob);
  const printWindow = window.open(url, '_blank');
  if (printWindow) {
    printWindow.onload = () => {
      printWindow.focus();
    };
  }
}

export function downloadPlainText(filename: string, text: string) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
