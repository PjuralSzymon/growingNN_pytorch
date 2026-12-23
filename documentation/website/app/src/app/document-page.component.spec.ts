import { TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { RouterTestingHarness } from '@angular/router/testing';
import { DocumentPageComponent } from './document-page.component';
import { CONTENT_PAGES } from './generated/content';

describe('DocumentPageComponent', () => {
  it('adds one copy button and copies the code text', async () => {
    // The rendered code block should remain idempotent and copy its text.

    // Arrange
    let copiedText = '';
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: (value: string) => {
          copiedText = value;
          return Promise.resolve();
        },
      },
    });
    TestBed.configureTestingModule({
      imports: [DocumentPageComponent],
      providers: [provideRouter([])],
    });
    const fixture = TestBed.createComponent(DocumentPageComponent);
    fixture.detectChanges();
    const pre = document.createElement('pre');
    const code = document.createElement('code');
    code.textContent = 'print("GrowingNN")';
    pre.appendChild(code);
    fixture.nativeElement.appendChild(pre);

    // Act
    fixture.componentInstance.ngAfterViewChecked();
    fixture.componentInstance.ngAfterViewChecked();
    const button = pre.querySelector<HTMLButtonElement>('.copy-code');
    button?.click();
    await Promise.resolve();

    // Assert
    expect(pre.querySelectorAll('.copy-code')).toHaveLength(1);
    expect(copiedText).toBe('print("GrowingNN")');
    expect(button?.textContent).toBe('Copied');
  });

  it('jumps to a heading of the same page when a link in the text points to it', async () => {
    // Arrange
    const page = CONTENT_PAGES[0];
    TestBed.configureTestingModule({
      providers: [provideRouter([{ path: '**', component: DocumentPageComponent }])],
    });
    const harness = await RouterTestingHarness.create(`/${page.slug}`);
    const content = harness.routeNativeElement?.querySelector('.article-content');
    const link = document.createElement('a');
    link.setAttribute('href', '#proof-1');
    content?.appendChild(link);

    // Act
    const click = new MouseEvent('click', { bubbles: true, cancelable: true });
    link.dispatchEvent(click);
    await harness.fixture.whenStable();

    // Assert
    expect(click.defaultPrevented).toBe(true);
    expect(TestBed.inject(Router).url).toBe(`/${page.slug}#proof-1`);
  });

  it('shows the LaTeX text of a formula as mathematics', async () => {
    // Arrange
    TestBed.configureTestingModule({
      imports: [DocumentPageComponent],
      providers: [provideRouter([])],
    });
    const fixture = TestBed.createComponent(DocumentPageComponent);
    fixture.detectChanges();
    const formula = document.createElement('div');
    formula.className = 'formula formula-block';
    formula.textContent = '\\frac{q}{g}';
    fixture.nativeElement.appendChild(formula);

    // Act
    fixture.componentInstance.ngAfterViewChecked();
    fixture.componentInstance.ngAfterViewChecked();
    await vi.waitFor(() => expect(formula.querySelector('.katex')).not.toBeNull());

    // Assert
    expect(formula.querySelectorAll('.katex-display')).toHaveLength(1);
    expect(formula.querySelector('mfrac')).not.toBeNull();
  });
});
