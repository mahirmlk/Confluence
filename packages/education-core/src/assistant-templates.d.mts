export interface LocalAssistantContext {
  algorithm?: string;
  dataset?: string;
}

export declare function generateLocalAssistantResponse(
  message: string,
  context?: LocalAssistantContext,
): string;
