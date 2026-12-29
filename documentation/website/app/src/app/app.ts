import { Component, HostListener, computed, signal, viewChild } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { CONTENT_PAGES } from './generated/content';
import { SearchDialogComponent } from './search-dialog.component';
import { ThemeService } from './theme.service';

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive, SearchDialogComponent],
  templateUrl: './app.html',
})
export class App {
  private readonly searchDialog = viewChild(SearchDialogComponent);

  protected readonly sidebarOpen = signal(false);
  protected readonly collapsed = signal<Record<string, boolean>>({});
  protected readonly algorithmPages = CONTENT_PAGES.filter((page) => page.section === 'Algorithm');
  protected readonly documentationGroups = computed(() => this.groupPages('Documentation'));
  protected readonly experimentGroups = computed(() => this.groupPages('Experiments'));

  constructor(protected readonly theme: ThemeService) {}

  @HostListener('document:keydown', ['$event'])
  protected handleShortcut(event: KeyboardEvent): void {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      this.searchDialog()?.open();
    }
  }

  protected toggleGroup(group: string): void {
    this.collapsed.update((state) => ({ ...state, [group]: !state[group] }));
  }

  protected closeSidebar(): void {
    this.sidebarOpen.set(false);
  }

  private groupPages(section: string): { category: string; pages: typeof CONTENT_PAGES }[] {
    const groups = new Map<string, typeof CONTENT_PAGES>();
    CONTENT_PAGES.filter((page) => page.section === section).forEach((page) => {
      groups.set(page.category, [...(groups.get(page.category) ?? []), page]);
    });
    return [...groups.entries()].map(([category, pages]) => ({ category, pages }));
  }
}
