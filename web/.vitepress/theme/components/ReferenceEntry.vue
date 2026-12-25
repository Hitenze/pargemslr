<script setup lang="ts">
import { formatAuthors, formatPages, type Reference } from "../references";

defineProps<{ reference: Reference }>();
</script>

<template>
    <span>
        {{ formatAuthors(reference.author) }} ({{ reference.year }}).
        <template v-if="reference.type === 'book'">
            <cite>{{ reference.title }}</cite
            ><template v-if="reference.edition">
                ({{ reference.edition }}nd ed.)</template
            >. {{ reference.publisher }}.
        </template>
        <template v-else-if="reference.type === 'report'">
            <cite>{{ reference.title }}</cite
            >. {{ reference.publisher }}.
        </template>
        <template v-else-if="reference.type === 'paper-conference'">
            {{ reference.title }}. In <cite>{{ reference.container }}</cite
            ><template v-if="reference.page"> (pp. {{ formatPages(reference.page) }})</template>.
        </template>
        <template v-else>
            {{ reference.title }}. <cite>{{ reference.container }}</cite>,
            {{ reference.volume
            }}<template v-if="reference.issue">({{ reference.issue }})</template
            >, {{ formatPages(reference.page) }}.
        </template>
        <a v-if="reference.DOI" :href="`https://doi.org/${reference.DOI}`"
            >doi:{{ reference.DOI }}</a
        ><template v-if="reference.DOI && reference.fulltext">. </template>
        <a v-if="reference.fulltext" :href="reference.fulltext">Free copy</a
        ><template v-if="reference.DOI || reference.fulltext">.</template>
    </span>
</template>
