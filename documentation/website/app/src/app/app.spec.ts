import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { App } from './app';
import notYetShown from '../../../content/experiments/not-yet-shown.json';
import { CONTENT_PAGES } from './generated/content';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideRouter([])],
    }).compileComponents();
  });

  it('should render the GrowingNN brand', async () => {
    // The application shell should always show the project brand.

    // Arrange
    const fixture = TestBed.createComponent(App);
    
    // Act
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    await fixture.whenStable();

    // Assert
    expect(compiled.querySelector('.brand')?.textContent).toContain('GrowingNN');
  });

  it('should list every experiment report under the name of its group', () => {
    // Arrange
    const reports = CONTENT_PAGES.filter((page) => page.section === 'Experiments');
    const fixture = TestBed.createComponent(App);

    // Act
    fixture.detectChanges();
    const groups = [...(fixture.nativeElement as HTMLElement).querySelectorAll('.nav-group:last-child .nav-subgroup')];

    // Assert
    expect(groups.map((group) => group.querySelector('span')?.textContent)).toEqual([...new Set(reports.map((page) => page.category))]);
    expect(groups.flatMap((group) => [...group.querySelectorAll('a')].map((link) => link.textContent))).toEqual(reports.map((page) => page.title));
  });

  it('should mark the reports of not-yet-shown.json, and only them', () => {
    // Arrange
    const fixture = TestBed.createComponent(App);

    // Act
    fixture.detectChanges();
    const marked = [...(fixture.nativeElement as HTMLElement).querySelectorAll('a.not-yet-shown')];

    // Assert
    expect(marked.map((link) => link.getAttribute('href')?.split('-')[1])).toEqual(notYetShown);
  });

  it('should open search when Control K is pressed', () => {
    // The global shortcut should call the readonly search view query.

    // Arrange
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();

    // Act
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true }));
    fixture.detectChanges();

    // Assert
    expect((fixture.nativeElement as HTMLElement).querySelector('.search-dialog.open')).not.toBeNull();
  });
});
